import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from infer_pipeline import BrightnessPredictor, iter_frames, run_video  # noqa: E402

CLASSES = ["A", "B", "C"]


def make_video(path, n, bright_frames, size=(64, 36)):
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 25, size)
    for i in range(n):
        v = 255 if i in bright_frames else 40
        w.write(np.full((size[1], size[0], 3), v, dtype=np.uint8))
    w.release()


def test_iter_frames_step(tmp_path):
    vid = str(tmp_path / "v.avi")
    make_video(vid, 21, {4})
    assert len(list(iter_frames(vid, None, 1))) == 21
    frames = list(iter_frames(vid, None, 2))          # frames 0, 2, ..., 20
    assert len(frames) == 11
    assert frames[2].mean() > 200                       # sampled frame 2 == video frame 4


def test_event_frames_are_mapped_back_to_original_video(tmp_path):
    vid = str(tmp_path / "v.avi")
    flashes = {100, 430, 898}                           # all even -> kept by step 2
    make_video(vid, 900, flashes)
    events, scores = run_video(vid, BrightnessPredictor(3, class_idx=1), CLASSES,
                               clip_len=100, stride=25, threshold=0.3,
                               nms_window=5, frame_step=2)
    assert scores.shape[0] == 450                       # sampled frames only
    assert {(e.frame, e.label) for e in events} == {(f, "B") for f in flashes}
