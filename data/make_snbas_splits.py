import glob, os, zipfile

os.makedirs("data/snbas_splits", exist_ok=True)
for z in glob.glob("data/snbas/SN-BAS-2024/*.zip"):
    split = os.path.basename(z).replace(".zip", "")
    games = set()
    with zipfile.ZipFile(z) as f:
        for name in f.namelist():
            parts = name.split("/")
            if len(parts) >= 4:
                games.add("/".join(parts[:3]))
    with open(f"data/snbas_splits/{split}.txt", "w", encoding="utf-8") as out:
        out.write("\n".join(sorted(games)))
    print(split, len(games))