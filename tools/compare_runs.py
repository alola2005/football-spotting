import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402
from evaluate import (FPS, evaluate_at, load_ground_truth, load_predictions,  # noqa: E402
                      make_resolver, trapezoid_mean)

ap = argparse.ArgumentParser(description="Compare two prediction folders on one split")
ap.add_argument("--task", choices=["snas", "snbas"], required=True)
ap.add_argument("--split", default="test")
ap.add_argument("--a", required=True, help="baseline predictions folder")
ap.add_argument("--b", required=True, help="fine-tuned predictions folder")
ap.add_argument("--tolerances", type=float, nargs="+", default=[1, 2, 3, 4, 5])
ap.add_argument("--min_gt", type=int, default=5,
                help="second summary only counts classes with at least this many true events")
args = ap.parse_args()

classes, expected, gt = load_ground_truth(args.task, args.split)
resolve = make_resolver(args.task, sorted({g for g, _ in expected}))
n_gt = {c: sum(len(v) for v in gt.get(c, {}).values()) for c in range(1, len(classes) + 1)}
all_cls = list(n_gt)
keep = [c for c in all_cls if n_gt[c] >= args.min_gt]


def run(pred_dir):
    pred = load_predictions(pred_dir, classes, resolve)[0]
    per = []
    for d in args.tolerances:
        _, aps = evaluate_at(pred, gt, len(classes), d * 0.5 * FPS)
        per.append(aps)
    return per


def mean_over(per_tol, cls):
    out = []
    for aps in per_tol:
        vals = [aps[c] for c in cls if not np.isnan(aps[c])]
        out.append(float(np.mean(vals)) if vals else float("nan"))
    return out


def avg_of(vals):
    return trapezoid_mean(args.tolerances, vals) if len(vals) > 1 else vals[0]


def class_avg(per, c):
    vals = [t[c] for t in per]
    if any(np.isnan(v) for v in vals):
        return float("nan")
    return avg_of(vals)


def f(x, w=8):
    return ("n/a" if np.isnan(x) else f"{100 * x:.1f}").rjust(w)


def delta(x, w=8):
    return ("n/a" if np.isnan(x) else f"{100 * x:+.1f}").rjust(w)


pa, pb = run(args.a), run(args.b)
t0 = format(args.tolerances[0], "g")
print(f"{args.task} {args.split}")
print(f"{'':42s}{'baseline':>10s}{'fine-tuned':>12s}{'change':>10s}")
for label, cls in (("all classes", all_cls), (f"classes with >= {args.min_gt} events", keep)):
    ma, mb = mean_over(pa, cls), mean_over(pb, cls)
    print(f"{'mAP@' + t0 + 's, ' + label:42s}{f(ma[0], 10)}{f(mb[0], 12)}{delta(mb[0] - ma[0], 10)}")
    print(f"{'Average-mAP, ' + label:42s}{f(avg_of(ma), 10)}{f(avg_of(mb), 12)}"
          f"{delta(avg_of(mb) - avg_of(ma), 10)}")
print(f"\n{'class (avg over tolerances)':28s}{'GT':>6s}{'baseline':>10s}{'fine-tuned':>12s}{'change':>10s}")
for c, name in enumerate(classes, start=1):
    a, b = class_avg(pa, c), class_avg(pb, c)
    print(f"{name:28s}{n_gt[c]:6d}{f(a, 10)}{f(b, 12)}{delta(b - a, 10)}")
print("\nSmall differences are noise: this sample has only a few games, and the rare classes "
      "(Penalty, Red card, Yellow->red card) have 1 to 3 events.")