import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

FPS = 25


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [l.strip().replace("\\", "/") for l in f if l.strip()]


def match_class(preds, gts, tol):
    """Greedy matching for ONE class.
    preds: list of (video_key, frame, confidence)
    gts:   dict video_key -> list of frames
    A prediction is a true positive if an unmatched ground-truth event of the
    same class in the same video is within tol frames (the nearest is used).
    Returns (flags, n_gt); flags[i] is True for a true positive, with the
    predictions sorted by confidence from high to low."""
    order = sorted(range(len(preds)), key=lambda i: -preds[i][2])
    garr = {k: np.array(v, dtype=float) for k, v in gts.items()}
    used = {k: np.zeros(len(v), dtype=bool) for k, v in gts.items()}
    flags = []
    for i in order:
        key, frame, _conf = preds[i]
        hit = False
        if key in garr and len(garr[key]) > 0:
            d = np.abs(garr[key] - frame)
            d[used[key]] = np.inf
            j = int(np.argmin(d))
            if d[j] <= tol:
                used[key][j] = True
                hit = True
        flags.append(hit)
    n_gt = sum(len(v) for v in gts.values())
    return np.array(flags, dtype=bool), n_gt


def average_precision(flags, n_gt):
    """All-point interpolated AP. NaN if the class has no ground truth."""
    if n_gt == 0:
        return float("nan")
    if len(flags) == 0:
        return 0.0
    tp = np.cumsum(flags)
    fp = np.cumsum(~flags)
    recall = tp / n_gt
    precision = tp / (tp + fp)
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_at(pred, gt, n_classes, tol):
    """mAP at one tolerance (in frames). pred: {cls: [(key, frame, conf)]},
    gt: {cls: {key: [frames]}}. Classes without ground truth are ignored."""
    aps = {}
    for c in range(1, n_classes + 1):
        flags, n_gt = match_class(pred.get(c, []), gt.get(c, {}), tol)
        aps[c] = average_precision(flags, n_gt)
    valid = [v for v in aps.values() if not np.isnan(v)]
    m = float(np.mean(valid)) if valid else float("nan")
    return m, aps


def trapezoid_mean(xs, ys):
    xs, ys = list(xs), list(ys)
    if len(xs) == 1:
        return ys[0]
    area = sum((ys[i] + ys[i + 1]) / 2 * (xs[i + 1] - xs[i]) for i in range(len(xs) - 1))
    return area / (xs[-1] - xs[0])


def make_resolver(task, games):
    """Map the "video" value of a prediction file (a game id or a video path,
    with / or \\) and an optional half to the key (game, half) of the ground truth."""
    ordered = sorted(games, key=len, reverse=True)

    def resolve(video, half=None):
        v = str(video).replace("\\", "/")
        game = next((g for g in ordered if g.lower() in v.lower()), None)
        if game is None:
            return None
        if task == "snbas":
            return (game, 1)
        if half is not None:
            return (game, int(half))
        name = os.path.basename(v)
        if name[:2] in ("1_", "2_"):
            return (game, int(name[0]))
        return None

    return resolve


def load_ground_truth(task, split):
    gt = defaultdict(lambda: defaultdict(list))
    expected = set()
    if task == "snas":
        import labels as L
        for g in read_lines(f"data/splits/{split}.txt"):
            ev = L.parse_game(f"data/SoccerNet/{g}/Labels-v2.json")
            for half in (1, 2):
                expected.add((g, half))
                for frame, cls, _team in ev[half]:
                    gt[cls][(g, half)].append(frame)
    else:
        import labels_snbas as L
        for g in read_lines(f"data/snbas_splits/{split}.txt"):
            expected.add((g, 1))
            events = L.parse_game(f"data/snbas/extracted/{g}/Labels-ball.json")
            for frame, cls, _team in events:
                gt[cls][(g, 1)].append(frame)
    gt = {c: dict(v) for c, v in gt.items()}
    return L.CLASSES, expected, gt


def load_predictions(pred_dir, classes, resolve):
    name_to_idx = {c: i + 1 for i, c in enumerate(classes)}
    pred = defaultdict(list)
    seen, unresolved, duplicates, skipped = set(), [], [], []
    bad_time = 0
    paths = sorted(glob.glob(os.path.join(pred_dir, "**", "*.json"), recursive=True))
    if not paths:
        raise SystemExit("No .json files found in " + pred_dir)
    for path in paths:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict) or "video" not in data or "events" not in data:
            skipped.append(path)
            continue
        key = resolve(data["video"], data.get("half"))
        if key is None:
            unresolved.append((path, data["video"]))
            continue
        if key in seen:
            duplicates.append(path)
            continue
        seen.add(key)
        if data.get("fps", FPS) != FPS:
            print("warning: fps is not 25 in", path)
        for e in data["events"]:
            label = e["label"]
            if label not in name_to_idx:
                raise SystemExit(f"Unknown label {label!r} in {path}")
            frame = int(e["frame"])
            if "time_ms" in e and abs(e["time_ms"] - frame * 1000 / FPS) > 1000 / FPS:
                bad_time += 1
            pred[name_to_idx[label]].append((key, frame, float(e["confidence"])))
    return dict(pred), seen, unresolved, duplicates, skipped, bad_time


def pct(x, width=6):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a".rjust(width)
    return f"{100 * x:.1f}".rjust(width)


def main():
    ap = argparse.ArgumentParser(description="Action spotting evaluation (mAP at time tolerances)")
    ap.add_argument("--task", choices=["snas", "snbas"], required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--pred_dir", required=True)
    ap.add_argument("--tolerances", type=float, nargs="+", default=[1, 2, 3, 4, 5],
                    help="tolerances in seconds")
    ap.add_argument("--tol_mode", choices=["half", "full"], default="half",
                    help="half: delta is a window width (+-delta/2); full: +-delta")
    ap.add_argument("--headline", type=float, default=1.0,
                    help="tolerance (s) for the per-class table")
    ap.add_argument("--conf", type=float, default=0.3,
                    help="confidence threshold for the TP/FP/FN columns")
    ap.add_argument("--out", default=None, help="optional JSON file for the results")
    args = ap.parse_args()

    classes, expected, gt = load_ground_truth(args.task, args.split)
    resolve = make_resolver(args.task, sorted({g for g, _ in expected}))
    pred, videos, unresolved, duplicates, skipped, bad_time = load_predictions(
        args.pred_dir, classes, resolve)
    if not videos:
        raise SystemExit("None of the prediction files could be matched to a game of "
                         f"the {args.split} split. Example 'video' value: "
                         + (str(unresolved[0][1]) if unresolved else "none"))
    n_cls = len(classes)
    scale = 0.5 if args.tol_mode == "half" else 1.0

    missing = sorted(expected - videos)
    print(f"task={args.task} split={args.split}: {len(expected)} ground-truth videos, "
          f"{len(videos)} matched prediction videos")
    if missing:
        print(f"WARNING: no predictions for {len(missing)} videos "
              f"(their events count as missed), e.g. {missing[0]}")
    if unresolved:
        print(f"WARNING: {len(unresolved)} files not matched to the split, e.g. "
              f"{unresolved[0][0]} (video = {unresolved[0][1]})")
    if duplicates:
        print(f"WARNING: {len(duplicates)} duplicate files ignored, e.g. {duplicates[0]}")
    if skipped:
        print(f"note: {len(skipped)} json files are not prediction files and were skipped")
    if bad_time:
        print(f"WARNING: {bad_time} events where time_ms does not match frame / 25 fps")
    confs = [p[2] for lst in pred.values() for p in lst]
    n_gt_total = sum(len(v) for d in gt.values() for v in d.values())
    print(f"ground-truth events: {n_gt_total}, predictions: {len(confs)}")
    if confs and min(confs) > 0.1:
        print(f"WARNING: the lowest prediction confidence is {min(confs):.2f}. If the "
              "predictions were cut at a threshold, mAP is understated: run the inference "
              "again with --threshold 0.01.")

    tols = args.tolerances
    maps = []
    for d in tols:
        m, _ = evaluate_at(pred, gt, n_cls, d * scale * FPS)
        maps.append(m)
        print(f"mAP@{d:g}s: {100 * m:.2f}")
    avg = trapezoid_mean(tols, maps) if len(tols) > 1 else maps[0]
    if len(tols) > 1:
        print(f"Average-mAP over {tols[0]:g}-{tols[-1]:g}s: {100 * avg:.2f}")

    tol_h = args.headline * scale * FPS
    _, aps = evaluate_at(pred, gt, n_cls, tol_h)
    print(f"\nPer class at {args.headline:g}s (TP/FP/FN use confidence >= {args.conf}):")
    print(f"{'class':28s}{'GT':>7s}{'pred':>7s}{'AP':>7s}{'TP':>7s}{'FP':>7s}{'FN':>7s}"
          f"{'prec':>7s}{'rec':>7s}")
    for c, name in enumerate(classes, start=1):
        n_gt = sum(len(v) for v in gt.get(c, {}).values())
        n_pred = len(pred.get(c, []))
        sel = [p for p in pred.get(c, []) if p[2] >= args.conf]
        flags, _ = match_class(sel, gt.get(c, {}), tol_h)
        tp = int(flags.sum())
        fp = len(flags) - tp
        fn = n_gt - tp
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rec = tp / n_gt if n_gt else float("nan")
        print(f"{name:28s}{n_gt:7d}{n_pred:7d}{pct(aps[c], 7)}{tp:7d}{fp:7d}{fn:7d}"
              f"{pct(prec, 7)}{pct(rec, 7)}")
    print("n/a = the class has no ground-truth events in this split")

    if args.out:
        def clean(x):
            return None if isinstance(x, float) and np.isnan(x) else x
        res = {"task": args.task, "split": args.split, "pred_dir": args.pred_dir,
               "tol_mode": args.tol_mode, "tolerances_s": tols,
               "mAP": [clean(m) for m in maps], "average_mAP": clean(avg),
               "per_class_AP": {classes[c - 1]: clean(v) for c, v in aps.items()}}
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print("saved", args.out)


if __name__ == "__main__":
    main()