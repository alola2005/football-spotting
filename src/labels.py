import json

FPS = 25

# The 17 classes found in your label files (checked on 20 games).
# 0 is reserved for background. Check the order against the class file in
# the T-DEED repo (data/ folder) with B, because the pretrained model
# expects its own order.
CLASSES = ["Penalty", "Kick-off", "Goal", "Substitution", "Offside",
           "Shots on target", "Shots off target", "Clearance", "Ball out of play",
           "Throw-in", "Foul", "Indirect free-kick", "Direct free-kick", "Corner",
           "Yellow card", "Red card", "Yellow->red card"]
CLASS_TO_IDX = {c: i + 1 for i, c in enumerate(CLASSES)}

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