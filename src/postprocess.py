"""Turn per-frame class scores into a short list of events (peak picking + NMS)."""
from typing import Dict, List, Sequence, Union

import numpy as np

from predictions import Event


def pick_events(scores: np.ndarray, class_names: Sequence[str],
                threshold: float = 0.3,
                nms_window: Union[int, Dict[str, int]] = 10) -> List[Event]:
    """scores: [T, C] in 0..1, one column per class (background excluded).

    For each class: keep frames with score >= threshold, take the highest
    first, and suppress other frames within `nms_window` frames of it.
    `nms_window` can be one int or a {class name: int} dict. Tune threshold
    and window on the validation games, not the test games.
    """
    scores = np.asarray(scores, dtype=np.float32)
    if scores.ndim != 2 or scores.shape[1] != len(class_names):
        raise ValueError(f"scores shape {scores.shape} does not match "
                         f"{len(class_names)} classes")
    events = []
    T = scores.shape[0]
    for c, name in enumerate(class_names):
        window = nms_window[name] if isinstance(nms_window, dict) else nms_window
        col = scores[:, c]
        cand = np.flatnonzero(col >= threshold)
        if cand.size == 0:
            continue
        cand = cand[np.argsort(-col[cand], kind="stable")]
        suppressed = np.zeros(T, dtype=bool)
        for f in cand:
            if suppressed[f]:
                continue
            events.append(Event(int(f), name, float(col[f])))
            suppressed[max(0, f - window): f + window + 1] = True
    events.sort(key=lambda e: (e.frame, e.label))
    return events


def soft_nms_events(scores: np.ndarray, class_names: Sequence[str],
                    threshold: float = 0.2,
                    window: Union[int, Dict[str, int]] = 12) -> List[Event]:
    """The post-processing of the original T-DEED inference (soft NMS).

    Same rule as soft_non_maximum_supression in the original util/eval.py:
    per class, take the highest-scoring frame, then multiply the scores of
    frames within `window` of it by (distance / window) ** 2 and continue until
    the best remaining score is below `threshold`. Frames close to a picked
    event are almost removed; frames at the edge of the window survive with a
    reduced score. `window` is in sampled frames (12 for ball actions, 6 for
    SoccerNet, the second value of WINDOWS_SNB / WINDOWS_SN).
    """
    scores = np.asarray(scores, dtype=np.float32)
    if scores.ndim != 2 or scores.shape[1] != len(class_names):
        raise ValueError(f"scores shape {scores.shape} does not match "
                         f"{len(class_names)} classes")
    events = []
    for c, name in enumerate(class_names):
        w = window[name] if isinstance(window, dict) else window
        col = scores[:, c]
        frames = np.flatnonzero(col >= threshold)
        sc = col[frames].astype(np.float64)
        alive = np.ones(len(frames), dtype=bool)
        while alive.any():
            idx = np.flatnonzero(alive)
            j = idx[np.argmax(sc[idx])]          # first maximum, like max() on a list
            if sc[j] < threshold:
                break
            events.append(Event(int(frames[j]), name, float(sc[j])))
            dist = np.abs(frames - frames[j])
            near = alive & (dist <= w)
            sc[near] *= dist[near] ** 2 / float(w ** 2)
            alive[j] = False
    events.sort(key=lambda e: (e.frame, e.label))
    return events