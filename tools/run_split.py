"""Run src/infer_pipeline.py on every video of a split (one JSON per video)."""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [l.strip().replace("\\", "/") for l in f if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["snas", "snbas"], required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--threshold", default="0.01",
                    help="low on purpose: mAP needs the whole precision-recall curve")
    ap.add_argument("--size", default=None,
                    help="WxH, e.g. 796x448 (default: frames as they are)")
    args = ap.parse_args()

    if args.task == "snas":
        games = read_lines(os.path.join(ROOT, "data", "splits", f"{args.split}.txt"))
        classes, head = "data/classes/soccernet.txt", "soccernet"
    else:
        games = read_lines(os.path.join(ROOT, "data", "snbas_splits", f"{args.split}.txt"))
        classes, head = "data/classes/soccernetball.txt", "ball"
    os.makedirs(args.out_dir, exist_ok=True)

    jobs = []
    for g in games:
        if args.task == "snas":
            for half in (1, 2):
                jobs.append((g, half, f"data/videos-224p/{g}/{half}_224p.mkv"))
        else:
            jobs.append((g, 1, f"data/snbas/extracted/{g}/224p.mp4"))

    for g, half, video in jobs:
        out = os.path.join(args.out_dir, g.replace("/", "__") + f"__half{half}.json")
        if os.path.exists(out):
            print("skip", out)
            continue
        cmd = [sys.executable, os.path.join(ROOT, "src", "infer_pipeline.py"),
               "--video", os.path.join(ROOT, video), "--out", out,
               "--classes", os.path.join(ROOT, classes),
               "--checkpoint", args.checkpoint, "--head", head,
               "--threshold", str(args.threshold)]
        if args.size:
            cmd += ["--size", args.size]
        print("running", video)
        subprocess.run(cmd, check=True)
    print("done:", len(jobs), "videos ->", args.out_dir)


if __name__ == "__main__":
    main()