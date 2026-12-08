import argparse
import csv
import os
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402
from evaluate import FPS, load_ground_truth, load_predictions, make_resolver  # noqa: E402


def clock(half, frame):
    s = int(round(frame / FPS))
    return f"{half} - {s // 60:02d}:{s % 60:02d}"


def main():
    ap = argparse.ArgumentParser(description="Error analysis: where and why the model fails")
    ap.add_argument("--task", choices=["snas", "snbas"], required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--pred_dir", required=True)
    ap.add_argument("--tol", type=float, default=2.0,
                    help="tolerance window in seconds (+-tol/2), like evaluate.py")
    ap.add_argument("--wide", type=float, default=10.0,
                    help="wide window in seconds (+-wide/2): tells timing errors from spurious ones")
    ap.add_argument("--conf", type=float, default=0.3, help="confidence threshold")
    ap.add_argument("--csv", default=None, help="write every error to this CSV file")
    args = ap.parse_args()

    classes, expected, gt = load_ground_truth(args.task, args.split)
    resolve = make_resolver(args.task, sorted({g for g, _ in expected}))
    pred = load_predictions(args.pred_dir, classes, resolve)[0]
    n_cls = len(classes)
    tol = args.tol * 0.5 * FPS
    wide = args.wide * 0.5 * FPS

    gt_tmp = defaultdict(lambda: ([], []))
    for c, per_key in gt.items():
        for key, frames in per_key.items():
            for f in frames:
                gt_tmp[key][0].append(f)
                gt_tmp[key][1].append(c)
    gt_all = {k: (np.array(v[0], dtype=float), np.array(v[1], dtype=int))
              for k, v in gt_tmp.items()}

    pr_tmp = defaultdict(lambda: ([], [], []))
    for c, lst in pred.items():
        for key, f, conf in lst:
            if conf >= args.conf:
                pr_tmp[key][0].append(f)
                pr_tmp[key][1].append(c)
                pr_tmp[key][2].append(conf)
    pred_all = {k: (np.array(v[0], dtype=float), np.array(v[1], dtype=int),
                    np.array(v[2], dtype=float)) for k, v in pr_tmp.items()}

    empty_f, empty_i = np.array([], dtype=float), np.array([], dtype=int)
    rows = []
    stats = {c: Counter() for c in range(1, n_cls + 1)}
    confusions = Counter()

    for c in range(1, n_cls + 1):
        st = stats[c]
        garr = {k: np.array(v, dtype=float) for k, v in gt.get(c, {}).items()}
        used = {k: np.zeros(len(v), dtype=bool) for k, v in garr.items()}
        st["gt"] = sum(len(v) for v in garr.values())
        sel = sorted([p for p in pred.get(c, []) if p[2] >= args.conf], key=lambda p: -p[2])
        st["pred"] = len(sel)

        for key, frame, conf in sel:
            if key in garr:
                d = np.abs(garr[key] - frame)
                dd = d.copy()
                dd[used[key]] = np.inf
                j = int(np.argmin(dd))
                if dd[j] <= tol:
                    used[key][j] = True
                    st["tp"] += 1
                    continue
            gf, gc = gt_all.get(key, (empty_f, empty_i))
            other = np.flatnonzero((gc != c) & (np.abs(gf - frame) <= tol))
            if key in garr and np.any(np.abs(garr[key] - frame) <= tol):
                kind, detail = "dup", ""
            elif len(other):
                j = other[np.argmin(np.abs(gf[other] - frame))]
                kind, detail = "confused", classes[gc[j] - 1]
                confusions[(c, int(gc[j]))] += 1
            elif key in garr and np.any(np.abs(garr[key] - frame) <= wide):
                kind, detail = "timing", ""
            else:
                kind, detail = "spurious", ""
            st["fp_" + kind] += 1
            rows.append(["FP", kind, classes[c - 1], key[0], key[1],
                         clock(key[1], frame), int(frame), f"{conf:.2f}", detail])

        for key, arr in garr.items():
            pf, pc, pconf = pred_all.get(key, (empty_f, empty_i, empty_f))
            for j in np.flatnonzero(~used[key]):
                f = arr[j]
                st["fn"] += 1
                wrong = np.flatnonzero((pc != c) & (np.abs(pf - f) <= tol))
                same_wide = np.flatnonzero((pc == c) & (np.abs(pf - f) <= wide))
                if len(wrong):
                    k = wrong[np.argmax(pconf[wrong])]
                    kind, detail = "wrong_class", classes[pc[k] - 1]
                elif len(same_wide):
                    k = same_wide[np.argmin(np.abs(pf[same_wide] - f))]
                    kind, detail = "timing", f"{int(pf[k] - f):+d} frames"
                else:
                    kind, detail = "missed", ""
                st["fn_" + kind] += 1
                rows.append(["FN", kind, classes[c - 1], key[0], key[1],
                             clock(key[1], int(f)), int(f), "", detail])

    print(f"task={args.task} split={args.split} | tolerance window {args.tol:g}s "
          f"(+-{args.tol / 2:g}s), wide {args.wide:g}s, confidence >= {args.conf}")
    print("FN (missed true events): tim = same class predicted but too far off, "
          "cls = another class predicted at the right moment, mis = nothing near")
    print("FP (wrong predictions): dup = event already matched by another prediction, "
          "cnf = a true event of another class is there, tim = right class but too far, "
          "spu = no true event nearby\n")
    print(f"{'class':26s}{'GT':>6s}{'pred':>6s}{'TP':>6s} |{'FNtim':>6s}{'FNcls':>6s}{'FNmis':>6s}"
          f" |{'FPdup':>6s}{'FPcnf':>6s}{'FPtim':>6s}{'FPspu':>6s}")
    total = Counter()
    for c, name in enumerate(classes, start=1):
        s = stats[c]
        total.update(s)
        print(f"{name:26s}{s['gt']:6d}{s['pred']:6d}{s['tp']:6d} |{s['fn_timing']:6d}"
              f"{s['fn_wrong_class']:6d}{s['fn_missed']:6d} |{s['fp_dup']:6d}"
              f"{s['fp_confused']:6d}{s['fp_timing']:6d}{s['fp_spurious']:6d}")
    print(f"{'TOTAL':26s}{total['gt']:6d}{total['pred']:6d}{total['tp']:6d} |{total['fn_timing']:6d}"
          f"{total['fn_wrong_class']:6d}{total['fn_missed']:6d} |{total['fp_dup']:6d}"
          f"{total['fp_confused']:6d}{total['fp_timing']:6d}{total['fp_spurious']:6d}")

    if confusions:
        print("\nMost common confusions (predicted class where a true event of another class was):")
        for (p, t), n in confusions.most_common(10):
            print(f"  predicted {classes[p - 1]} where the true event was {classes[t - 1]}: {n}")

    if args.csv:
        os.makedirs(os.path.dirname(args.csv) or ".", exist_ok=True)
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["type", "kind", "class", "game", "half", "game_time", "frame",
                        "confidence", "detail"])
            w.writerows(sorted(rows, key=lambda r: (r[3], r[4], r[6])))
        print(f"\nsaved {len(rows)} errors to {args.csv}")


if __name__ == "__main__":
    main()