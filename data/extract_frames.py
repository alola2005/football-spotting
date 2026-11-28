import os, subprocess, sys

n = int(sys.argv[1])
with open("data/subset_games.txt", encoding="utf-8") as f:
    games = [g.strip().replace("\\", "/") for g in f if g.strip()][:n]

def extract(game, half):
    src = f"data/videos-224p/{game}/{half}_224p.mkv"
    out = f"data/frames/{game}/half{half}"
    if os.path.exists(f"{out}/.done"):
        print("skip", game, half)
        return
    os.makedirs(out, exist_ok=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-i", src,
                    "-q:v", "2", "-start_number", "0",
                    f"{out}/frame%d.jpg"], check=True)
    with open(f"{out}/.done", "w") as f:
        f.write("ok")
    print("done", game, half)

for g in games:
    for h in (1, 2):
        extract(g, h)