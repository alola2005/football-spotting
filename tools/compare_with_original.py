"""Compare our T-DEED rebuild with the authors' original code on the same clip.

    python tools/compare_with_original.py --orig-repo "D:\\path\\to\\T-DEED" \
        --checkpoint "C:\\...\\t - deed - baseline (soccernetball1).pt" [--video clip.mp4]

Run it from our project root. It loads the original model classes from the
cloned repo (read only, nothing is installed from it), loads the same checkpoint
into both models, runs the same 100-frame clip through both and prints the
largest differences. Without --video a random clip is used, which is enough to
test the maths. With --video, 100 frames sampled every 2nd frame are used.
"""
import argparse
import os
import sys
import types

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))


def load_clip(video, size, start, n=100, step=2):
    w, h = size
    if video is None:
        rng = np.random.default_rng(0)
        return rng.integers(0, 256, (n, h, w, 3), dtype=np.uint8)
    from itertools import islice
    from infer_pipeline import iter_frames
    frames = list(islice(iter_frames(video, size, step), start, start + n))
    if len(frames) < n:
        raise SystemExit(f"video has only {len(frames)} sampled frames after --start {start}, need {n}")
    return np.stack(frames)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig-repo", required=True, help="folder of the cloned arturxe2/T-DEED")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--video", default=None)
    ap.add_argument("--start", type=int, default=0, help="first sampled frame of the clip")
    ap.add_argument("--size", default="796x448")
    args = ap.parse_args()
    size = tuple(int(v) for v in args.size.lower().split("x"))

    # --- ours
    from tdeed.model import load_pretrained
    ours = load_pretrained(args.checkpoint)

    # --- original (its folder goes first on the path; it provides `model` and `util`)
    sys.path.insert(0, os.path.abspath(args.orig_repo))
    import timm
    real_create = timm.create_model
    # the original asks for ImageNet weights; the checkpoint overwrites them anyway
    timm.create_model = lambda name, pretrained=False, **kw: real_create(name, pretrained=False, **kw)
    from model.model import TDEEDModel
    from model.modules import FC2Layers
    cfg = types.SimpleNamespace(
        modality='rgb', temporal_arch='ed_sgp_mixer', radi_displacement=4,
        feature_arch='rny002_gsf', clip_len=100, n_layers=2, sgp_ks=9, sgp_r=4,
        num_classes=12, crop_dim=None)
    orig = TDEEDModel(device='cpu', args=cfg)
    # what update_pred_head([13, 18]) does, without its .cuda() call
    orig._model._pred_fine = FC2Layers(orig._model._feat_dim, [13, 18])
    orig._model._double_head = True
    orig._num_classes = 31
    orig.load(torch.load(args.checkpoint, map_location='cpu', weights_only=True))
    print("original model loaded the checkpoint (its own strict load): OK")

    # --- same input for both
    clip = load_clip(args.video, size, args.start)
    x = torch.from_numpy(clip).permute(0, 3, 1, 2).unsqueeze(0).float().contiguous()

    orig._model.eval()
    ours.eval()
    with torch.no_grad():
        o, _ = orig._model(x, inference=True)
        o_logits, o_displ = o['im_feat'], o['displ_feat']
        n_logits, n_displ = ours(x)
    d_logits = (o_logits - n_logits).abs().max().item()
    d_displ = (o_displ - n_displ).abs().max().item()

    # --- final scores (softmax + displacement), background column removed
    _, o_pred = orig.predict(x[0], use_amp=False)
    n_pred = ours.predict(clip)
    d_pred = np.abs(o_pred[0][:, 1:] - n_pred).max()

    print(f"input: {clip.shape}, source: {args.video or 'random'}")
    print(f"max abs difference, class logits       : {d_logits:.2e}")
    print(f"max abs difference, displacement       : {d_displ:.2e}")
    print(f"max abs difference, final class scores : {d_pred:.2e}")
    ok = d_logits < 1e-3 and d_displ < 1e-3 and d_pred < 1e-3
    print("RESULT: " + ("MATCH" if ok else "DIFFERENT - send this output to Claude"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())