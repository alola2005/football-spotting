"""Redo threshold + NMS on scores saved by `infer_pipeline.py --save-scores`.

    python tools/rescore.py --scores a.npz b.npz --out-dir preds --threshold 0.01 --nms soft

Writes one predictions JSON per .npz (same format as infer_pipeline.py, named
after the .npz file). No model and no video needed, so it runs in seconds and
can be repeated for many thresholds and NMS windows.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from infer_pipeline import events_from_scores, load_scores  # noqa: E402
from predictions import save_predictions  # noqa: E402


def default_window(head, nms):
    if nms == "hard":
        return 10
    return 12 if head == "ball" else 6      # WINDOWS_SNB[1] / WINDOWS_SN[1] of the original


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scores", nargs="+", required=True, help=".npz files")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--threshold", type=float, default=0.2)
    p.add_argument("--nms", choices=["soft", "hard"], default="soft")
    p.add_argument("--nms-window", type=int, default=None,
                   help="in sampled frames (default: 12 ball / 6 soccernet for soft, 10 for hard)")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    for path in args.scores:
        d = load_scores(path)
        window = args.nms_window or default_window(d["head"], args.nms)
        events = events_from_scores(d["scores"], d["classes"], args.threshold, window,
                                    d["frame_step"], args.nms)
        out = os.path.join(args.out_dir, os.path.splitext(os.path.basename(path))[0] + ".json")
        save_predictions(out, d["video"], events)
        print(f"{os.path.basename(path)}: {len(events)} events -> {out}")


if __name__ == "__main__":
    main()
