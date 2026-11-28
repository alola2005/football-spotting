import sys
from huggingface_hub import snapshot_download

n = int(sys.argv[1])
with open("data/subset_games.txt", encoding="utf-8") as f:
    games = f.read().split("\n")[:n]

patterns = [f"{g}/*_224p.mkv" for g in games]
print(patterns)

snapshot_download("SoccerNet/SoccerNet_raw_HQ", repo_type="dataset",
                  revision="videos-224p", allow_patterns=patterns,
                  local_dir="data/videos-224p")
print("download finished")