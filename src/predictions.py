"""Prediction format shared by the model, the evaluation and the integration step.

One JSON file per video:

{
  "video": "<game id or file name>",
  "fps": 25,
  "events": [
    {"frame": 1234, "time_ms": 49360, "label": "PASS",
     "confidence": 0.82, "team": null}
  ]
}

- `frame` is zero-based, counted at `fps` (25 for SoccerNet).
- `team` is null out of Phase 2. The integration step fills it from Phase 1
  tracking (team of the tracked player nearest the ball at `frame`).
"""
import json
from dataclasses import dataclass
from typing import List, Optional

FPS = 25


@dataclass
class Event:
    frame: int
    label: str
    confidence: float
    team: Optional[str] = None

    def time_ms(self, fps: int = FPS) -> int:
        return int(round(self.frame / fps * 1000))


def load_classes(path: str) -> List[str]:
    """Class names in T-DEED's class.txt order (index 0 = first class).

    The model's output channel i + 1 is names[i] when index 0 is background.
    """
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def save_predictions(path: str, video: str, events: List[Event], fps: int = FPS):
    events = sorted(events, key=lambda e: (e.frame, e.label))
    data = {
        "video": video,
        "fps": fps,
        "events": [
            {"frame": int(e.frame), "time_ms": e.time_ms(fps), "label": e.label,
             "confidence": round(float(e.confidence), 6), "team": e.team}
            for e in events
        ],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_predictions(path: str, classes: Optional[List[str]] = None):
    """Read and validate a predictions file. Returns (video, fps, [Event])."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    for key in ("video", "fps", "events"):
        if key not in data:
            raise ValueError(f"{path}: missing key '{key}'")
    events = []
    for i, e in enumerate(data["events"]):
        for key in ("frame", "label", "confidence"):
            if key not in e:
                raise ValueError(f"{path}: event {i} missing '{key}'")
        if classes is not None and e["label"] not in classes:
            raise ValueError(f"{path}: event {i} has unknown label '{e['label']}'")
        if int(e["frame"]) < 0:
            raise ValueError(f"{path}: event {i} has negative frame")
        events.append(Event(int(e["frame"]), e["label"], float(e["confidence"]),
                            e.get("team")))
    return data["video"], int(data["fps"]), events


def to_soccernet_results(events: List[Event], half: int, fps: int = FPS):
    """Entries for the 'predictions' list of a SoccerNet results_spotting.json.

    `frame` must be relative to the start of that half's video. Merge the
    lists of both halves and write {"UrlLocal": game, "predictions": [...]}.
    Format written from memory of the official files; check once against the
    SoccerNet package's evaluator before relying on it.
    """
    out = []
    for e in sorted(events, key=lambda e: e.frame):
        ms = e.time_ms(fps)
        total_s = ms // 1000
        out.append({
            "gameTime": f"{half} - {total_s // 60:02d}:{total_s % 60:02d}",
            "label": e.label,
            "position": str(ms),
            "half": str(half),
            "confidence": float(e.confidence),
        })
    return out
