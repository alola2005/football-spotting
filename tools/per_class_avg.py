import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402
from evaluate import (FPS, evaluate_at, load_ground_truth, load_predictions,  # noqa: E402
                      make_resolver, trapezoid_mean)

ap = argparse.ArgumentParser(description="Per-class AP at each tolerance and its average")
ap.add_argument("--task", choices=["snas", "snbas"], required=True)
ap.add_argument("--split", default="test")
ap.add_argument("--pred_dir", required=True)
ap.add_argument("--tolerances", type=float, nargs="+", default=[1, 2, 3, 4, 5])
args = ap.parse_args()

classes, expected, gt = load_ground_truth(args.task, args.split)
resolve = make_resolver(args.task, sorted({g for g, _ in expected}))
pred = load_predictions(args.pred_dir, classes, resolve)[0]

per_tol = []
for d in args.tolerances:
    _, aps = evaluate_at(pred, gt, len(classes), d * 0.5 * FPS)
    per_tol.append(aps)

head = f"{'class':28s}" + "".join(f"{'AP@' + format(d, 'g') + 's':>9s}" for d in args.tolerances)
print(head + f"{'avg':>9s}")
for c, name in enumerate(classes, start=1):
    vals = [t[c] for t in per_tol]
    if any(np.isnan(v) for v in vals):
        print(f"{name:28s}" + "".join(f"{'n/a':>9s}" for _ in vals) + f"{'n/a':>9s}")
        continue
    avg = trapezoid_mean(args.tolerances, vals) if len(vals) > 1 else vals[0]
    print(f"{name:28s}" + "".join(f"{100 * v:9.1f}" for v in vals) + f"{100 * avg:9.1f}")