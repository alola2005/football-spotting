import json
import os

FPS = 25
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_classes(path):
    """One class name per line. Index 0 is reserved for background."""
    with open(path, encoding="utf-8-sig") as f:
        names = [l.strip() for l in f if l.strip()]
    return names, {c: i + 1 for i, c in enumerate(names)}


CLASSES, CLASS_TO_IDX = load_classes(os.path.join(ROOT, "data", "classes", "soccernet.txt"))

# 'not applicable' (only used on 'Ball out of play') and anything else -> -1
TEAM_TO_IDX = {"home": 0, "away": 1}


def ms_to_frame(ms):
    return round(int(ms) / 1000 * FPS)


def parse_game(label_path):
    """Return {1: [(frame, class_idx, team_idx), ...], 2: [...]}"""
    with open(label_path, encoding="utf-8") as f:
        data = json.load(f)
    out = {1: [], 2: []}
    for a in data["annotations"]:
        half = int(a["gameTime"].split(" - ")[0])
        if a["label"] not in CLASS_TO_IDX:
            raise ValueError("Unknown label: " + a["label"])
        out[half].append((ms_to_frame(a["position"]),
                          CLASS_TO_IDX[a["label"]],
                          TEAM_TO_IDX.get(a.get("team"), -1)))
    return out