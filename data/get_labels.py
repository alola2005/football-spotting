from SoccerNet.Downloader import SoccerNetDownloader
from SoccerNet.utils import getListGames

dl = SoccerNetDownloader(LocalDirectory="data/SoccerNet")
dl.downloadGames(files=["Labels-v2.json"], split=["train", "valid", "test"])

games = (getListGames("train")[:12]
         + getListGames("valid")[:4]
         + getListGames("test")[:4])

with open("data/subset_games.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(games))

print(len(games), "games saved")
print(games[:3])