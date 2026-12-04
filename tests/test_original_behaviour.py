"""Our post-processing against the original T-DEED code (util/eval.py)."""
import copy
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from infer_pipeline import window_scores  # noqa: E402
from postprocess import soft_nms_events  # noqa: E402


def original_soft_nms(pred, window, threshold=0.01):
    """soft_non_maximum_supression from the original util/eval.py (GPL-3.0,
    https://github.com/arturxe2/T-DEED), copied only to test against."""
    preds = copy.deepcopy(pred)
    new_pred = []
    for video_pred in preds:
        events_by_label = defaultdict(list)
        for e in video_pred['events']:
            events_by_label[e['label']].append(e)

        events = []
        i = 0
        for v in events_by_label.values():
            if type(window) is not list:
                class_window = window
            else:
                class_window = window[i]
                i += 1
            while len(v) > 0:
                e1 = max(v, key=lambda x: x['score'])
                if e1['score'] < threshold:
                    break
                pos1 = [pos for pos, e in enumerate(v) if e['frame'] == e1['frame']][0]
                events.append(copy.deepcopy(e1))
                list_pos = [pos for pos, e in enumerate(v) if (
                    (e['frame'] >= e1['frame'] - class_window) & (e['frame'] <= e1['frame'] + class_window))]
                for pos in list_pos:
                    v[pos]['score'] = v[pos]['score'] * (np.abs(e1['frame'] - v[pos]['frame'])) ** 2 / (
                        (class_window + 0) ** 2)
                v.pop(pos1)

        events.sort(key=lambda x: x['frame'])
        new_video_pred = copy.deepcopy(video_pred)
        new_video_pred['events'] = events
        new_pred.append(new_video_pred)
    return new_pred


def original_candidates(scores, names, threshold):
    """process_frame_predictions_inference: every (frame, class) at or above threshold."""
    out = []
    for i in range(scores.shape[0]):
        for j, name in enumerate(names):
            if scores[i, j] >= threshold:
                out.append({'label': name, 'frame': i, 'score': scores[i, j].item()})
    return out


def test_soft_nms_equals_original_on_random_scores():
    names = ["A", "B", "C", "D"]
    rng = np.random.default_rng(0)
    for trial in range(20):
        scores = (rng.random((300, 4)) ** 4).astype(np.float32)   # many low, few high
        thr, w = 0.2, 12
        ours = soft_nms_events(scores, names, thr, w)
        ref = original_soft_nms([{'events': original_candidates(scores, names, thr)}], w, thr)
        ref = ref[0]['events']
        assert sorted((e.frame, e.label) for e in ours) == sorted((e['frame'], e['label']) for e in ref), trial
        ours_s = {(e.frame, e.label): e.confidence for e in ours}
        for e in ref:
            assert abs(ours_s[(e['frame'], e['label'])] - e['score']) < 1e-9


def test_votes_from_one_window_are_not_diluted():
    """Frame 75 gets 0.8 from the first window and nothing from the second one;
    the average must stay 0.8 (original behaviour), not 0.4."""
    calls = {"n": 0}

    def predictor(clip):
        out = np.zeros((len(clip), 2), np.float32)
        if calls["n"] == 0:
            out[75, 0] = 0.8
        calls["n"] += 1
        return out

    frames = (np.zeros((4, 4, 3), dtype=np.uint8) for _ in range(150))   # windows [0,100) and [50,150)
    sc = window_scores(frames, predictor, 2, clip_len=100, stride=50)
    assert abs(sc[75, 0] - 0.8) < 1e-6
    assert sc.shape == (150, 2)
