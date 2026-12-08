"""Video -> per-frame scores -> events, with a pluggable predictor.

The real model only has to provide `predict(clip)`:

    clip: uint8 array [T, H, W, 3], RGB, T == clip_len
    returns: float array [T, C] in 0..1, one column per class (no background)

Until the model is ready, use --dummy (a brightness-flash detector) to test
everything around it.
"""
import argparse
from typing import Callable, Iterator, Optional, Tuple

import cv2
import numpy as np

from postprocess import pick_events, soft_nms_events
from predictions import load_classes, save_predictions


def iter_frames(video_path: str, size: Optional[Tuple[int, int]] = None,
                frame_step: int = 1) -> Iterator[np.ndarray]:
    """Yield RGB uint8 frames one by one (never the whole video in memory).

    frame_step > 1 keeps only every frame_step-th frame (frames 0, step, 2*step, ...).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"cannot open video: {video_path}")
    try:
        i = -1
        while True:
            i += 1
            if i % frame_step != 0:           # skipped frame: decode cheaply
                if not cap.grab():
                    break
                continue
            ok, bgr = cap.read()
            if not ok:
                break
            if size is not None and (bgr.shape[1], bgr.shape[0]) != tuple(size):
                # default (bilinear) interpolation, like the original inference dataset
                bgr = cv2.resize(bgr, tuple(size))
            yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def video_info(video_path: str):
    cap = cv2.VideoCapture(video_path)
    info = (int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS))
    cap.release()
    return info


def window_scores(frames: Iterator[np.ndarray], predictor: Callable[[np.ndarray], np.ndarray],
                  num_classes: int, clip_len: int = 100, stride: int = 50,
                  expected_frames: int = 0) -> np.ndarray:
    """Run the predictor over overlapping windows; average scores where they overlap.

    A short last window is padded by repeating its last frame, and only the
    real frames are kept. Memory use is one clip, not the whole video.
    """
    if stride <= 0 or stride > clip_len:
        raise ValueError("need 0 < stride <= clip_len")
    cap = max(expected_frames, clip_len)
    total = np.zeros((cap, num_classes), dtype=np.float32)
    count = np.zeros(cap, dtype=np.float32)
    buf = []
    start = 0          # absolute index of buf[0]
    n_seen = 0

    def run(clip_frames, start_idx):
        nonlocal total, count
        valid = len(clip_frames)
        clip = list(clip_frames)
        if valid < clip_len:
            clip += [clip[-1]] * (clip_len - valid)
        out = np.asarray(predictor(np.stack(clip)), dtype=np.float32)
        if out.shape != (clip_len, num_classes):
            raise ValueError(f"predictor returned {out.shape}, expected "
                             f"{(clip_len, num_classes)}")
        end = start_idx + valid
        if end > total.shape[0]:
            extra = end - total.shape[0]
            total = np.pad(total, ((0, extra), (0, 0)))
            count = np.pad(count, (0, extra))
        total[start_idx:end] += out[:valid]
        # Like the original T-DEED inference: a frame only counts a window if that
        # window put some score on it. The model moves each frame's scores to the
        # frame where it predicts the event, so a frame that received no votes
        # from one window must not dilute the average.
        count[start_idx:end] += (out[:valid].sum(axis=1) != 0)

    last_run_end = 0
    for fr in frames:
        buf.append(fr)
        n_seen += 1
        if len(buf) == clip_len:
            run(buf, start)
            last_run_end = start + clip_len
            buf = buf[stride:]
            start += stride
    if n_seen == 0:
        raise ValueError("video has no frames")
    if last_run_end < n_seen:            # frames not yet covered by any window
        run(buf, start)
    total, count = total[:n_seen], count[:n_seen]
    return total / np.maximum(count, 1)[:, None]


class BrightnessPredictor:
    """Stand-in for the model: class `class_idx` fires on very bright frames."""

    def __init__(self, num_classes: int, class_idx: int = 0, level: float = 200.0):
        self.n, self.k, self.level = num_classes, class_idx, level

    def __call__(self, clip: np.ndarray) -> np.ndarray:
        out = np.zeros((clip.shape[0], self.n), dtype=np.float32)
        brightness = clip.reshape(clip.shape[0], -1).mean(axis=1)
        out[:, self.k] = (brightness > self.level).astype(np.float32) * 0.9
        return out


def run_video(video_path: str, predictor, class_names, size=None, clip_len=100,
              stride=50, threshold=0.3, nms_window=10, frame_step=1, nms="hard"):
    """Returns (events, scores).

    The model sees every frame_step-th frame; stride, nms_window and the rows
    of `scores` are in those sampled frames. Event frames in the result are
    converted back to frames of the original video (x frame_step).
    nms: "soft" = original T-DEED post-processing, "hard" = plain peak picking.
    """
    n_frames, _ = video_info(video_path)
    scores = window_scores(iter_frames(video_path, size, frame_step), predictor,
                           len(class_names), clip_len, stride,
                           expected_frames=n_frames // frame_step + 1)
    events = events_from_scores(scores, class_names, threshold, nms_window,
                                frame_step, nms)
    return events, scores


def events_from_scores(scores, class_names, threshold, nms_window, frame_step=1,
                       nms="hard"):
    """Per-frame scores [T, C] -> events, with frames converted back to the original video.

    Separate from run_video so that the (slow) model run can be done once, the
    scores saved (--save-scores), and threshold / NMS tuned afterwards.
    """
    pick = soft_nms_events if nms == "soft" else pick_events
    events = pick(scores, class_names, threshold, nms_window)
    for e in events:
        e.frame *= frame_step
    return events


def save_scores(path, scores, class_names, frame_step, video, video_fps, n_frames,
                head, size, clip_len, stride):
    """Save everything needed to redo the post-processing without the model."""
    np.savez_compressed(
        path, scores=np.asarray(scores, dtype=np.float32),
        classes=np.array(list(class_names)), frame_step=int(frame_step),
        video=str(video), video_fps=float(video_fps), n_frames=int(n_frames),
        head=str(head), size=np.array(size if size else [0, 0]),
        clip_len=int(clip_len), stride=int(stride))


def load_scores(path):
    """Inverse of save_scores. Returns a dict with plain Python / numpy values."""
    with np.load(path, allow_pickle=False) as z:
        return {"scores": z["scores"], "classes": [str(c) for c in z["classes"]],
                "frame_step": int(z["frame_step"]), "video": str(z["video"]),
                "video_fps": float(z["video_fps"]), "n_frames": int(z["n_frames"]),
                "head": str(z["head"]), "size": [int(v) for v in z["size"]],
                "clip_len": int(z["clip_len"]), "stride": int(z["stride"])}


def main():
    p = argparse.ArgumentParser(description="video -> events JSON")
    p.add_argument("--video", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--classes", required=True, help="class.txt (T-DEED order)")
    p.add_argument("--size", default=None, help="WxH to resize frames to, e.g. 398x224")
    p.add_argument("--clip-len", type=int, default=100)
    p.add_argument("--stride", type=int, default=None,
                   help="step between windows, in sampled frames "
                        "(default: 25 for ball, 50 for soccernet)")
    p.add_argument("--frame-step", type=int, default=None,
                   help="keep every N-th video frame (default: 2 for ball = 12.5 fps, "
                        "12 for soccernet; 1 with --dummy)")
    p.add_argument("--threshold", type=float, default=0.2,
                   help="minimum score (the original inference.py uses 0.2)")
    p.add_argument("--nms", choices=["soft", "hard"], default="soft",
                   help="soft = original T-DEED post-processing, hard = plain NMS")
    p.add_argument("--nms-window", type=int, default=None,
                   help="in sampled frames (default: 12 for ball, 6 for soccernet "
                        "with soft NMS; 10 with hard NMS)")
    p.add_argument("--save-scores", default=None, metavar="FILE.npz",
                   help="also save the per-frame scores, so threshold and NMS can be "
                        "tuned later with tools/rescore.py without rerunning the model")
    p.add_argument("--dummy", action="store_true", help="use the brightness stand-in")
    p.add_argument("--checkpoint", help="T-DEED checkpoint (.pt), e.g. soccernetball1")
    p.add_argument("--head", choices=["ball", "soccernet"], default="ball",
                   help="ball = 12 SNBAS classes, soccernet = 17 SNAS classes")
    args = p.parse_args()

    classes = load_classes(args.classes)
    if args.dummy:
        predictor = BrightnessPredictor(len(classes))
    elif args.checkpoint:
        import torch
        from tdeed.model import load_pretrained
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = load_pretrained(args.checkpoint, device=device)
        if args.head == "ball" and len(model.cfg.head_sizes) == 1:
            raise SystemExit("this checkpoint has a single SoccerNet head; use --head soccernet")
        head = model.resolve_head(0 if args.head == "ball" else 1)
        n_out = model.cfg.head_sizes[head] - 1
        if n_out != len(classes):
            raise SystemExit(f"--classes has {len(classes)} names but the {args.head} "
                             f"head predicts {n_out} classes")
        if args.clip_len != model.cfg.clip_len:
            raise SystemExit(f"--clip-len must be {model.cfg.clip_len} for this model")
        predictor = lambda clip: model.predict(clip, head=head)  # noqa: E731
    else:
        raise SystemExit("pass --checkpoint <file.pt> or --dummy")
    size = tuple(int(v) for v in args.size.lower().split("x")) if args.size else None
    ball = args.head == "ball"
    frame_step = args.frame_step or (1 if args.dummy else (2 if ball else 12))
    stride = args.stride or (25 if (ball and not args.dummy) else 50)
    nms_window = args.nms_window or ((12 if ball else 6) if args.nms == "soft" else 10)
    events, scores = run_video(args.video, predictor, classes, size, args.clip_len,
                               stride, args.threshold, nms_window, frame_step, args.nms)
    save_predictions(args.out, args.video, events)
    print(f"frame step {frame_step}, window stride {stride}: "
          f"{len(events)} events -> {args.out}")
    if args.save_scores:
        n_frames, video_fps = video_info(args.video)
        save_scores(args.save_scores, scores, classes, frame_step, args.video,
                    video_fps, n_frames, args.head, size, args.clip_len, stride)
        print(f"scores -> {args.save_scores}")
    top = np.argsort(-scores.max(axis=0))[:3]
    print("highest score per class (top 3): " +
          ", ".join(f"{classes[c]} {scores[:, c].max():.2f}" for c in top))


if __name__ == "__main__":
    main()