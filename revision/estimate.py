"""Rough planning estimate, excluding non-inference costs. No resource management."""
import argparse
import json
from pathlib import Path


def estimate(folder, masks, hourly):
    def read(name):
        return json.loads((folder / (name + ".json")).read_text())
    check = read("passed")
    if check["images"] != 32 or not check["settings"]["device"].startswith("cuda"):
        raise ValueError("A complete 32-image CUDA pilot is required")
    if masks <= 0 or (hourly is not None and hourly <= 0):
        raise ValueError("Provide a positive number of evaluations and a positive rate")
    runs = [read(stage) for stage in ("baseline", "keep_all", "low", "restored")]
    if any(len(row["records"]) != 32 for row in runs):
        raise ValueError("Missing pilot records")
    if any(runs[0]["records"] != runs[i]["records"] for i in (1, 3)):
        raise ValueError("Identity check failed")
    slow = max(row["seconds"] for row in runs)
    hours = slow / 32 * 200 * masks / 3600
    return dict(checkpoint=check["settings"]["checkpoint"]["repo"], masks=masks,
                peak_allocated_gib=max(r["peak_allocated_bytes"] for r in runs)/2**30,
                estimated_hours=hours, estimated_usd=None if hourly is None else hours * hourly)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--masks", type=int, default=1)
    p.add_argument("--hourly", type=float)
    args = p.parse_args()
    print(json.dumps(estimate(args.folder, args.masks, args.hourly), indent=2))
    print("Planning only. Excludes loading, scoring, storage, final evaluations and idle time.")
