import json
import os
import sys

import cv2
import numpy as np
import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))

from infer_pipeline import BrightnessPredictor, run_video, window_scores  # noqa: E402
from inspect_checkpoint import analyze, compare_with_model, find_state_dict  # noqa: E402
from postprocess import pick_events  # noqa: E402
from predictions import (Event, load_classes, load_predictions, save_predictions,  # noqa: E402
                         to_soccernet_results)

DATA = os.path.join(HERE, "..", "data")
SNAS = load_classes(os.path.join(DATA, "classes", "soccernet.txt"))
SNBAS = load_classes(os.path.join(DATA, "classes", "soccernetball.txt"))


def test_class_files():
    assert len(SNAS) == 17 and SNAS[0] == "Penalty" and SNAS[-1] == "Yellow->red card"
    assert len(SNBAS) == 12 and SNBAS[0] == "PASS" and SNBAS[-1] == "GOAL"


def test_pick_events_nms_and_threshold():
    s = np.zeros((100, 2), dtype=np.float32)
    s[10, 0] = 0.9
    s[12, 0] = 0.6      # within window of 10 -> suppressed
    s[40, 0] = 0.5
    s[40, 1] = 0.2      # below threshold
    ev = pick_events(s, ["A", "B"], threshold=0.3, nms_window=5)
    assert [(e.frame, e.label) for e in ev] == [(10, "A"), (40, "A")]
    # per-class window dict
    ev2 = pick_events(s, ["A", "B"], 0.3, {"A": 1, "B": 1})
    assert [(e.frame, e.label) for e in ev2] == [(10, "A"), (12, "A"), (40, "A")]


def test_pick_events_shape_check():
    with pytest.raises(ValueError):
        pick_events(np.zeros((10, 3)), ["A", "B"])


def test_predictions_roundtrip(tmp_path):
    p = tmp_path / "p.json"
    save_predictions(str(p), "game1", [Event(50, "GOAL", 0.7), Event(10, "PASS", 0.9)])
    video, fps, ev = load_predictions(str(p), SNBAS)
    assert video == "game1" and fps == 25
    assert [e.frame for e in ev] == [10, 50]          # sorted
    assert ev[0].team is None
    data = json.load(open(p))
    assert data["events"][0]["time_ms"] == 400


def test_predictions_validation(tmp_path):
    p = tmp_path / "bad.json"
    json.dump({"video": "v", "fps": 25, "events": [{"frame": 1, "label": "NOPE",
                                                    "confidence": 0.5}]}, open(p, "w"))
    with pytest.raises(ValueError):
        load_predictions(str(p), SNBAS)


def test_soccernet_export():
    out = to_soccernet_results([Event(25 * 75, "Goal", 0.8)], half=2)
    assert out == [{"gameTime": "2 - 01:15", "label": "Goal", "position": "75000",
                    "half": "2", "confidence": 0.8}]


def test_window_scores_overlap_and_tail():
    """Every frame gets covered, including the short tail, and averaging is exact."""
    frames = (np.full((4, 4, 3), i % 256, dtype=np.uint8) for i in range(237))

    def predictor(clip):                    # score = first pixel value / 255
        return np.repeat(clip[:, 0, 0, 0:1].astype(np.float32) / 255, 2, axis=1)

    sc = window_scores(frames, predictor, 2, clip_len=100, stride=50)
    assert sc.shape == (237, 2)
    expected = (np.arange(237) % 256) / 255
    assert np.allclose(sc[:, 0], expected, atol=1e-6)


def test_window_scores_short_video():
    frames = (np.zeros((4, 4, 3), dtype=np.uint8) for _ in range(30))
    sc = window_scores(frames, lambda c: np.zeros((len(c), 3), np.float32), 3, 100, 50)
    assert sc.shape == (30, 3)


def test_window_scores_rejects_wrong_predictor_shape():
    frames = (np.zeros((4, 4, 3), dtype=np.uint8) for _ in range(120))
    with pytest.raises(ValueError):
        window_scores(frames, lambda c: np.zeros((len(c), 5), np.float32), 3, 100, 50)


def make_flash_video(path, flashes, n=900, size=(64, 36)):
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 25, size)
    assert w.isOpened()
    for i in range(n):
        v = 255 if i in flashes else 40
        w.write(np.full((size[1], size[0], 3), v, dtype=np.uint8))
    w.release()


def test_end_to_end_on_generated_video(tmp_path):
    flashes = {100, 430, 899}                 # one near the end, in the tail window
    vid = str(tmp_path / "v.avi")
    make_flash_video(vid, flashes)
    events, scores = run_video(vid, BrightnessPredictor(len(SNBAS), class_idx=7),
                               SNBAS, size=(32, 18), clip_len=100, stride=50,
                               threshold=0.3, nms_window=10)
    assert scores.shape == (900, 12)
    assert {(e.frame, e.label) for e in events} == {(f, "SHOT") for f in flashes}


def test_inspect_analyze_and_compare():
    shapes = {"_features._net.stem.0.weight": (32, 3, 3, 3),
              "_pred_fine.weight": (13, 256), "_pred_fine.bias": (13,),
              "_pred_team.weight": (1, 256), "_pred_displ.weight": (1, 256)}
    s = analyze(shapes)
    assert s["possible_class_outputs"] == {"_pred_fine.weight": (13, 256)}
    assert s["team_keys"] == ["_pred_team.weight"]
    assert s["displacement_keys"] == ["_pred_displ.weight"]

    sd = {"a": np.zeros((2, 2)), "b": np.zeros(3)}
    assert find_state_dict({"epoch": 3, "model": sd})[0] == "model"
    assert find_state_dict(sd)[0] == "<top level>"
    with pytest.raises(ValueError):
        find_state_dict({"epoch": 3})

    class Fake:                                # stands in for an nn.Module
        def state_dict(self):
            return {"_pred_fine.weight": np.zeros((12, 256)), "x": np.zeros(1)}
    diff = compare_with_model(shapes, Fake())
    assert diff["shape_mismatch"] == [("_pred_fine.weight", (13, 256), (12, 256))]
    assert "x" in diff["missing_in_checkpoint"]
    assert "_pred_team.weight" in diff["unexpected_in_checkpoint"]
