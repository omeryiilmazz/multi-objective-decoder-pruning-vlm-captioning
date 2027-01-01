"""Exact 2D maximization HV of the cumulative archive, relative to (0, 0)."""
import argparse
import json
import math
from pathlib import Path


def hv(points):
    # Sweep right to left. The previous height is already covered.
    height = 0.0
    strips = []
    for x, y in sorted(points, reverse=True):
        if not (math.isfinite(x) and math.isfinite(y) and 0 <= x < 1 and y >= 0):
            raise ValueError("Expected finite total reduction fractions and nonnegative raw CIDEr")
        if y > height:
            strips.append(x * (y - height))
            height = y
    return math.fsum(strips)


def progress(data, step=30):
    config = data["config"]
    rows = data["rows"]
    if step < 1 or not 0 < len(rows) <= config["budget"]:
        raise ValueError("Invalid checkpoint interval or archive length")
    seen, points, curve = set(), [], []
    seconds = 0.
    for i, r in enumerate(rows, 1):
        mask = r["mask"]
        if (len(mask) != config["blocks"] or set(mask) - set("01") or
                2 * mask.count("0") > len(mask) or mask in seen):
            raise ValueError("Invalid or duplicate mask")
        seen.add(mask)
        points.append((r["drop"], r["cider"]))
        seconds += r["seconds"]
        if i % step == 0 or i == len(rows):
            curve.append(dict(unique=i, hv=hv(points), evaluation_seconds=seconds))
    return dict(identity=data["identity"], complete=len(rows)==config["budget"],
                reference=[0, 0], objectives=["whole_model_drop_fraction", "raw_cider"],
                method=config["method"], seed=config["seed"], step=step, curve=curve)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--step", type=int, default=30)
    args = parser.parse_args()
    archive = json.loads((args.folder / "evaluations.json").read_text())
    report = progress(archive, args.step)
    target = args.folder / "hv_progress.json"
    target.with_suffix(".tmp").write_text(json.dumps(report, indent=2, allow_nan=False))
    target.with_suffix(".tmp").replace(target)
    print(json.dumps(report, indent=2))
