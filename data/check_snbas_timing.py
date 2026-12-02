import json, subprocess
from collections import Counter

game = "england_efl/2019-2020/2019-10-01 - Blackburn Rovers - Nottingham Forest"
root = "data/snbas/extracted/" + game

with open(root + "/Labels-ball.json", encoding="utf-8") as f:
    ann = json.load(f)["annotations"]

halves = Counter(a["gameTime"].split(" - ")[0] for a in ann)
print("events per half value:", dict(halves))
for h in sorted(halves):
    pos = [int(a["position"]) for a in ann if a["gameTime"].split(" - ")[0] == h]
    print("half", h, ": positions from", min(pos) / 1000, "s to", max(pos) / 1000, "s")

for name in ("224p.mp4", "720p.mp4"):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,r_frame_rate:format=duration",
         "-of", "default=nw=1", root + "/" + name],
        capture_output=True, text=True)
    print(name, out.stdout.replace("\n", "  "), out.stderr.strip())