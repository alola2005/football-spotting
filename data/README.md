\# Data setup (SNAS, 224p)



Each person downloads their own copy with their own approved Hugging Face

account. Videos and frames are never shared or committed (dataset NDA).



Run from the project root, with the venv active:



1\. python data\\get\_labels.py              (downloads labels, writes subset\_games.txt)

2\. python data\\fix\_games.py               (makes game paths use "/")

3\. python data\\download\_videos.py 20      (224p videos, about 7 GB)

4\. python data\\extract\_frames.py 20       (frames, about 59 GB)

5\. python data\\measure\_frames.py          (check: 40 halves, none short)



\## Numbers (measured)

\- 20 games (12 train, 4 valid, 4 test), all England EPL 2014-2016

\- Frames are 398x224, 25 fps, about 2.95 GB per game, 58.91 GB in total

\- Layout: data/frames/<league>/<season>/<game>/half1|half2/frameN.jpg



\## Labels

\- 17 classes, 0 = background (see src/labels.py)

\- Team: home = 0, away = 1, anything else = -1

\- "not applicable" appears only on "Ball out of play"

\- Rare classes in these 20 games: Red card 4, Penalty 3, Yellow->red card 1



\## Loader

SNASClips returns (frames\[T,3,H,W], event\_labels\[T], team\_labels\[T]).



# Data setup (SNBAS, 224p)

Source: SoccerNet/SN-BAS-2024 on Hugging Face (NDA-gated, request access with your
own account). Never share the data. The zips need no password.

1. hf download SoccerNet/SN-BAS-2024 --repo-type dataset --local-dir data\snbas\SN-BAS-2024 --include "train.zip" --include "valid.zip" --include "test.zip" --include "README.md"
2. python data\unzip_snbas.py
3. python data\make_snbas_splits.py
4. python data\extract_snbas_frames.py

## Numbers
- 7 games, all england_efl 2019-2020 (4 train, 1 valid, 2 test)
- One video per game (no halves), 25 fps, about 5715 s, 224p = 398x224
- 142,887 frames and 2.78 GB for the first game
- 12 classes, 0 = background (see src/labels_snbas.py)
- Events are in milliseconds: frame = round(position / 1000 * 25)
- Layout: data/snbas/frames/<league>/<season>/<game>/frameN.jpg
- Labels include a home/away team field, returned by the loader as a third output

## Loader
SNBASClips returns (frames[T,3,H,W], event_labels[T], team_labels[T]).

