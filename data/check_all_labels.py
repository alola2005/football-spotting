import json
from collections import Counter

with open("data/subset_games.txt", encoding="utf-8") as f:
    games = f.read().split("\n")

labels, teams, per_label_team = Counter(), Counter(), Counter()
for g in games:
    with open(f"data/SoccerNet/{g}/Labels-v2.json", encoding="utf-8") as f:
        lab = json.load(f)
    for a in lab["annotations"]:
        labels[a["label"]] += 1
        teams[a.get("team", "none")] += 1
        if a.get("team") == "not applicable":
            per_label_team[a["label"]] += 1

print("Games:", len(games))
print("Number of classes:", len(labels))
for k, v in sorted(labels.items(), key=lambda x: -x[1]):
    print(f"  {k}: {v}")
print("Team values:", dict(teams))
print("'not applicable' by class:", dict(per_label_team))