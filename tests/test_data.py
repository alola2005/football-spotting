import sys
sys.path.insert(0, "src")

from labels import ms_to_frame, CLASS_TO_IDX, CLASSES, parse_game


def first_game():
    with open("data/subset_games.txt", encoding="utf-8") as f:
        return f.read().split("\n")[0].strip()


def test_ms_to_frame():
    assert ms_to_frame(1000) == 25
    assert ms_to_frame(0) == 0


def test_classes():
    assert len(CLASSES) == 17 and len(set(CLASSES)) == 17
    assert min(CLASS_TO_IDX.values()) == 1


def test_parse_first_game():
    g = first_game()
    ev = parse_game(f"data/SoccerNet/{g}/Labels-v2.json")
    # first event of the Chelsea-Burnley game: Kick-off, away team, frame 0
    assert ev[1][0] == (0, CLASS_TO_IDX["Kick-off"], 1)


def test_loader():
    from dataset import SNASClips
    g = first_game()
    ds = SNASClips([g], "data/SoccerNet", "data/frames", clip_len=100, stride=500)
    x, y, t = ds[0]
    assert x.shape[0] == 100 and x.shape[1] == 3
    assert y.shape == (100,) and t.shape == (100,)
    assert y[0].item() == CLASS_TO_IDX["Kick-off"]
    assert t[0].item() == 1