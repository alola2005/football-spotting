import os
import sys

import labels
import labels_snbas
from evaluate import read_lines
from predictions import Event, save_predictions

task, split, out = sys.argv[1], sys.argv[2], sys.argv[3]
shift = int(sys.argv[4]) if len(sys.argv) > 4 else 0
os.makedirs(out, exist_ok=True)

if task == "snbas":
    L = labels_snbas
    games = read_lines(f"data/snbas_splits/{split}.txt")
else:
    L = labels
    games = read_lines(f"data/splits/{split}.txt")

for g in games:
    if task == "snbas":
        parts = {1: L.parse_game(f"data/snbas/extracted/{g}/Labels-ball.json")}
    else:
        parts = L.parse_game(f"data/SoccerNet/{g}/Labels-v2.json")
    for half, ev in parts.items():
        if task == "snbas":
            video = f"data/snbas/extracted/{g}/224p.mp4"
        else:
            video = f"data/videos-224p/{g}/{half}_224p.mkv"
        video = video.replace("/", "\\")        # like a Windows run of the real pipeline
        events = [Event(f + shift, L.CLASSES[c - 1], 1.0) for f, c, _t in ev]
        name = g.replace("/", "__") + f"__half{half}.json"
        save_predictions(os.path.join(out, name), video, events)
print("wrote", len(games), "games to", out)