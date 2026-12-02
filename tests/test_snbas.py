import sys
sys.path.insert(0, "src")

from labels_snbas import CLASSES, CLASS_TO_IDX, parse_game

GAME = "england_efl/2019-2020/2019-10-01 - Blackburn Rovers - Nottingham Forest"
LABELS = f"data/snbas/extracted/{GAME}/Labels-ball.json"


def test_classes():
    assert len(CLASSES) == 12 and len(set(CLASSES)) == 12
    assert min(CLASS_TO_IDX.values()) == 1


def test_parse_first_events():
    ev = parse_game(LABELS)
    # PASS by the away team at 680 ms -> frame 17
    assert ev[0] == (17, CLASS_TO_IDX["PASS"], 1)
    # DRIVE by the away team at 2400 ms -> frame 60
    assert ev[1] == (60, CLASS_TO_IDX["DRIVE"], 1)


def test_loader_shapes():
    from dataset_snbas import SNBASClips
    ds = SNBASClips([GAME], "data/snbas/extracted", "data/snbas/frames",
                    clip_len=100, stride=500)
    x, y, t = ds[0]
    assert x.shape[0] == 100 and x.shape[1] == 3
    assert y.shape == (100,) and t.shape == (100,)
    assert y[17].item() == CLASS_TO_IDX["PASS"]
    assert y[60].item() == CLASS_TO_IDX["DRIVE"]