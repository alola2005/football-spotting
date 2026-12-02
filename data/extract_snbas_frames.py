import glob, os, subprocess, sys

ROOT = "data/snbas/extracted"
OUT = "data/snbas/frames"
limit = int(sys.argv[1]) if len(sys.argv) > 1 else None

games = sorted(os.path.dirname(p) for p in glob.glob(f"{ROOT}/*/*/*/224p.mp4"))
print("games found:", len(games))
if limit:
    games = games[:limit]

for gdir in games:
    rel = os.path.relpath(gdir, ROOT).replace("\\", "/")
    out = f"{OUT}/{rel}"
    if os.path.exists(out + "/.done"):
        print("skip", rel)
        continue
    os.makedirs(out, exist_ok=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-i", os.path.join(gdir, "224p.mp4"),
                    "-q:v", "2", "-start_number", "0", out + "/frame%d.jpg"], check=True)
    with open(out + "/.done", "w") as fh:
        fh.write("ok")
    files = [e for e in os.scandir(out) if e.name.endswith(".jpg")]
    gb = sum(e.stat().st_size for e in files) / 1e9
    print("done", rel, len(files), "frames", f"{gb:.2f} GB")