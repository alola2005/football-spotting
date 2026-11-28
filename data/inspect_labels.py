import json

with open("data/subset_games.txt", encoding="utf-8") as f:
    g = f.read().split("\n")[0]

with open(f"data/SoccerNet/{g}/Labels-v2.json", encoding="utf-8") as f:
    lab = json.load(f)

print(g)
print(lab.keys())
for a in lab["annotations"][:5]:
    print(a)

labels = sorted({a["label"] for a in lab["annotations"]})
teams = sorted({a.get("team", "none") for a in lab["annotations"]})
print(labels)
print(teams)