import json

from labels import ms_to_frame, TEAM_TO_IDX

# The 12 classes, in the order the challenge description lists them.
# 0 is reserved for background. Check the order against the class file
# in the T-DEED repo (data/ folder) with B.
CLASSES = ["PASS", "DRIVE", "HEADER", "HIGH PASS", "OUT", "CROSS", "THROW IN",
           "SHOT", "BALL PLAYER BLOCK", "PLAYER SUCCESSFUL TACKLE",
           "FREE KICK", "GOAL"]
CLASS_TO_IDX = {c: i + 1 for i, c in enumerate(CLASSES)}


def parse_game(label_path):
    """Return [(frame, class_idx, team_idx), ...] for the single game video."""
    with open(label_path, encoding="utf-8") as f:
        data = json.load(f)
    out = []
    for a in data["annotations"]:
        if a["label"] not in CLASS_TO_IDX:
            raise ValueError("Unknown label: " + a["label"])
        out.append((ms_to_frame(a["position"]),
                    CLASS_TO_IDX[a["label"]],
                    TEAM_TO_IDX.get(a.get("team"), -1)))
    return out