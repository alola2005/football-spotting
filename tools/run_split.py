"""Run src/infer_pipeline.py on every video of a split.

For each video it writes
  <out_dir>/<name>.json   predictions (format of src/predictions.py)
  <out_dir>/<name>.npz    per-frame class scores (--save-scores), for tools/rescore.py
Finished videos are skipped, so the run can be restarted.
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [l.strip().replace("\\", "/") for l in f if l.strip()]


def build_jobs(args):
    """List of (name, video_path)."""
    if args.video:
        stem = os.path.splitext(os.path.basename(args.video))[0]
        return [(stem, args.video)]
    jobs = []
    if args.task == "snas":
        src = args.source or "224p"
        games = read_lines(os.path.join(ROOT, "data", "splits", f"{args.split}.txt"))
        for g in games:
            for half in (1, 2):
                path = os.path.join(ROOT, "data", f"videos-{src}", g, f"{half}_{src}.mkv")
                jobs.append((g.replace("/", "__") + f"__half{half}", path))
    else:
        src = args.source or "720p"
        games = read_lines(os.path.join(ROOT, "data", "snbas_splits", f"{args.split}.txt"))
        for g in games:
            path = os.path.join(ROOT, "data", "snbas", "extracted", g, f"{src}.mp4")
            jobs.append((g.replace("/", "__") + "__half1", path))
    return jobs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=["snas", "snbas"], required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--video", default=None,
                    help="run one video instead of a split (for tests)")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--source", choices=["224p", "720p"], default=None,
                    help="video version to read (default: 720p for snbas, 224p for snas)")
    ap.add_argument("--size", default=None,
                    help="WxH or 'none' (default: 796x448 for snbas, 398x224 for snas)")
    ap.add_argument("--threshold", default="0.01",
                    help="low on purpose: mAP needs the whole precision-recall curve")
    ap.add_argument("--nms", choices=["soft", "hard"], default="soft")
    ap.add_argument("--limit", type=int, default=None, help="only the first N videos")
    args = ap.parse_args()

    ball = args.task == "snbas"
    classes = os.path.join(ROOT, "data", "classes",
                           "soccernetball.txt" if ball else "soccernet.txt")
    head = "ball" if ball else "soccernet"
    size = args.size or ("796x448" if ball else "398x224")

    jobs = build_jobs(args)
    if args.limit:
        jobs = jobs[:args.limit]
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"{len(jobs)} videos | head {head} | size {size} | nms {args.nms} | "
          f"threshold {args.threshold} | checkpoint {args.checkpoint}")

    t_all = time.time()
    for i, (name, video) in enumerate(jobs, 1):
        base = os.path.join(args.out_dir, name)
        if os.path.exists(base + ".json") and os.path.exists(base + ".npz"):
            print(f"[{i}/{len(jobs)}] skip {name}")
            continue
        if not os.path.exists(video):
            raise SystemExit("video not found: " + video)
        cmd = [sys.executable, os.path.join(ROOT, "src", "infer_pipeline.py"),
               "--video", video, "--out", base + ".json", "--classes", classes,
               "--checkpoint", args.checkpoint, "--head", head,
               "--threshold", str(args.threshold), "--nms", args.nms,
               "--save-scores", base + ".npz"]
        if size.lower() != "none":
            cmd += ["--size", size]
        t0 = time.time()
        result = subprocess.run(cmd)
        if result.returncode != 0:
            raise SystemExit(f"infer_pipeline.py failed on {video} (exit code {result.returncode})")
        print(f"[{i}/{len(jobs)}] {name}: {time.time() - t0:.0f} s")
    print(f"done in {(time.time() - t_all) / 60:.1f} min -> {args.out_dir}")


if __name__ == "__main__":
    main()