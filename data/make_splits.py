import os
from SoccerNet.utils import getListGames

with open("data/subset_games.txt", encoding="utf-8") as f:
    subset = [g.strip().replace("\\", "/") for g in f if g.strip()]

os.makedirs("data/splits", exist_ok=True)
for split in ("train", "valid", "test"):
    official = {g.replace("\\", "/") for g in getListGames(split)}
    chosen = [g for g in subset if g in official]
    with open(f"data/splits/{split}.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(chosen))
    print(split, len(chosen))