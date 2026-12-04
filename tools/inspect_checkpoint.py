"""Inspect a T-DEED checkpoint: what is inside, output sizes, team head, size.

    python tools/inspect_checkpoint.py "path/to/file.pt" [--out summary.json] [--keys keys.txt]

Loads with weights_only=True. If that fails, do NOT switch it off for a file
whose source you cannot verify (pickles can run code).
"""
import argparse
import json
import sys
from collections import OrderedDict

STATE_KEYS = ("model", "state_dict", "model_state_dict", "net", "module")


def find_state_dict(obj):
    """Return (name_of_where_found, {key: tensor}) for the weights inside obj."""
    def tensors(d):
        return isinstance(d, dict) and d and any(hasattr(v, "shape") for v in d.values())
    if tensors(obj):
        return "<top level>", obj
    if isinstance(obj, dict):
        for k in STATE_KEYS:
            if k in obj and tensors(obj[k]):
                return k, obj[k]
        for k, v in obj.items():
            if tensors(v):
                return k, v
    raise ValueError("no state dict found; top-level keys: " +
                     (str(list(obj.keys())) if isinstance(obj, dict) else str(type(obj))))


def numel(shape):
    n = 1
    for s in shape:
        n *= int(s)
    return n


def analyze(shapes, top=2):
    """shapes: {param name: shape tuple}. Pure-python so it is easy to test."""
    groups = OrderedDict()
    for name, shp in shapes.items():
        g = ".".join(name.split(".")[:top])
        n, p = groups.get(g, (0, 0))
        groups[g] = (n + 1, p + numel(shp))
    total = sum(numel(s) for s in shapes.values())
    out_like = {k: tuple(v) for k, v in shapes.items()
                if len(v) >= 1 and int(v[0]) in (12, 13, 17, 18) and "weight" in k
                and ("pred" in k or "cls" in k or "class" in k or "head" in k
                     or "fc" in k or "out" in k)}
    team = [k for k in shapes if "team" in k.lower()]
    displ = [k for k in shapes if "displ" in k.lower()]
    return {"num_tensors": len(shapes), "total_params_M": round(total / 1e6, 3),
            "groups": {g: {"tensors": n, "params_M": round(p / 1e6, 3)}
                       for g, (n, p) in groups.items()},
            "possible_class_outputs": out_like, "team_keys": team, "displacement_keys": displ}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--out", help="write the summary as JSON")
    ap.add_argument("--keys", help="write every key and shape to this text file")
    args = ap.parse_args()

    import torch
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    where, sd = find_state_dict(ck)
    shapes = OrderedDict((k, tuple(v.shape)) for k, v in sd.items() if hasattr(v, "shape"))
    summary = analyze(shapes)
    summary["file"] = args.checkpoint
    summary["state_dict_found_in"] = where
    summary["top_level_keys"] = list(ck.keys()) if isinstance(ck, dict) else None

    print(f"file: {args.checkpoint}")
    print(f"weights found in: {where}; top-level keys: {summary['top_level_keys']}")
    print(f"{summary['num_tensors']} tensors, {summary['total_params_M']} M parameters")
    print("parameter groups:")
    for g, v in summary["groups"].items():
        print(f"  {g:40s} {v['tensors']:4d} tensors {v['params_M']:8.3f} M")
    print("possible class-output layers (first dim 12/13/17/18):")
    for k, v in summary["possible_class_outputs"].items():
        print(f"  {k} {v}")
    print("team keys:", summary["team_keys"] or "none")
    print("displacement keys:", summary["displacement_keys"] or "none")
    print("Output of 13 / 18 suggests a background slot at index 0; "
          "12 / 17 suggests none.")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    if args.keys:
        with open(args.keys, "w", encoding="utf-8") as f:
            for k, v in shapes.items():
                f.write(f"{k}\t{v}\n")


def compare_with_model(shapes, model):
    """Names/shapes that differ between a checkpoint and your rebuilt model.

    Use during the rebuild: it is the same check load_state_dict(strict=True)
    does, but it lists everything at once and shows shape mismatches.
    """
    own = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    missing = sorted(set(own) - set(shapes))
    unexpected = sorted(set(shapes) - set(own))
    wrong_shape = sorted((k, shapes[k], own[k]) for k in set(own) & set(shapes)
                         if tuple(shapes[k]) != own[k])
    return {"missing_in_checkpoint": missing, "unexpected_in_checkpoint": unexpected,
            "shape_mismatch": wrong_shape}


if __name__ == "__main__":
    sys.exit(main())
