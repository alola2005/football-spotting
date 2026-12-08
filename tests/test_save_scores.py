import json
import os
import subprocess
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from infer_pipeline import (BrightnessPredictor, events_from_scores, load_scores,  # noqa: E402
                            run_video, save_scores)

CLASSES = ["A", "B", "C"]


def make_video(path, n, bright, size=(64, 36)):
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 25, size)
    for i in range(n):
        w.write(np.full((size[1], size[0], 3), 255 if i in bright else 40, dtype=np.uint8))
    w.release()


def test_save_load_roundtrip(tmp_path):
    scores = np.random.default_rng(0).random((50, 3)).astype(np.float32)
    f = str(tmp_path / "s.npz")
    save_scores(f, scores, CLASSES, 2, "game/1", 25.0, 100, "ball", (796, 448), 100, 25)
    d = load_scores(f)
    assert np.array_equal(d["scores"], scores)
    assert d["classes"] == CLASSES and d["frame_step"] == 2 and d["head"] == "ball"
    assert d["video"] == "game/1" and d["size"] == [796, 448] and d["n_frames"] == 100


def test_rescoring_gives_same_events_as_the_direct_run(tmp_path):
    vid = str(tmp_path / "v.avi")
    make_video(vid, 400, {100, 300})
    pred = BrightnessPredictor(3, class_idx=1)
    events, scores = run_video(vid, pred, CLASSES, clip_len=100, stride=25, threshold=0.3,
                               nms_window=5, frame_step=2, nms="soft")
    f = str(tmp_path / "s.npz")
    save_scores(f, scores, CLASSES, 2, vid, 25.0, 400, "ball", None, 100, 25)
    d = load_scores(f)
    again = events_from_scores(d["scores"], d["classes"], 0.3, 5, d["frame_step"], "soft")
    assert [(e.frame, e.label, round(e.confidence, 6)) for e in again] == \
           [(e.frame, e.label, round(e.confidence, 6)) for e in events]
    # lower threshold on the saved scores can only add events, never need the model again
    assert len(events_from_scores(d["scores"], d["classes"], 0.01, 5, 2, "soft")) >= len(events)


def test_rescore_cli_writes_json(tmp_path):
    scores = np.zeros((60, 3), np.float32)
    scores[10, 2] = 0.8
    f = str(tmp_path / "game_h1.npz")
    save_scores(f, scores, CLASSES, 2, "game/1", 25.0, 120, "ball", None, 100, 25)
    out = tmp_path / "preds"
    subprocess.run([sys.executable, os.path.join(HERE, "..", "tools", "rescore.py"),
                    "--scores", f, "--out-dir", str(out), "--threshold", "0.01"], check=True)
    data = json.load(open(out / "game_h1.json"))
    assert data["video"] == "game/1"
    assert [(e["frame"], e["label"]) for e in data["events"]] == [(20, "C")]   # row 10 x step 2
