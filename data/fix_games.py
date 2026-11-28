with open("data/subset_games.txt", encoding="utf-8") as f:
    games = [g.strip().replace("\\", "/") for g in f if g.strip()]

with open("data/subset_games.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(games))

print(len(games), "games")
print(games[:2])