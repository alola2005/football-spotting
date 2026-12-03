import json
import os

from labels import ms_to_frame, TEAM_TO_IDX, load_classes, ROOT

CLASSES, CLASS_TO_IDX = load_classes(os.path.join(ROOT, "data", "classes", "soccernetball.txt"))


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