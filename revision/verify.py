"""Verify local files against the designated reference sets before GPU work."""
import argparse
import platform
from pathlib import Path
import json

import PIL
from prepare import SOURCE_HASHES, check, digest, read_image, parse, save, split_ids


def verify(root, full=False):
    refs = {}
    for key, expected in SOURCE_HASHES.items():
        path = root / "sources" / (key + ".json")
        check(digest(path) == expected, f"Source changed: {key}")
        refs[key] = parse(path, key == "nocaps")
    ids = split_ids(refs["val"], refs["test"])
    ids["nocaps"] = sorted(refs["nocaps"])
    dimensions = {int(item["id"]): (item["width"], item["height"])
                  for item in json.loads((root / "sources/nocaps.json").read_bytes())["images"]}
    hashes = {}
    summary = {}
    for group, wanted in ids.items():
        sample = not full and group in ("ranking", "confirmation", "test", "nocaps")
        manifest = root / ("diagnostics" if sample else "manifests") / (group + ".json")
        obj = json.loads(manifest.read_bytes())
        check(obj["split"] == group and obj["diagnostic"] == sample, "Wrong stage")
        rows = obj["images"]
        actual = {row["id"] for row in rows}
        check(len(rows) == len(actual), "Duplicate image IDs")
        check((bool(actual) and actual <= set(wanted)) if sample else actual == set(wanted),
              f"Invalid membership in {group}")
        key = group if group in ("test", "nocaps") else "val"
        check(obj["dataset"] == ("nocaps" if key == "nocaps" else "coco"), "Wrong dataset")
        for row in rows:
            expected = refs[key][row["id"]]
            check(all(row[k] == v for k, v in expected.items()), "Reference mismatch")
            path = root / "images" / group / expected["file_name"]
            check(str(path.relative_to(root)) == row["path"], "Unexpected path")
            image = read_image(path)
            if key == "nocaps":
                check(image.size == dimensions[row["id"]], f"Dimension mismatch: {path}")
            image.close()
            h = digest(path)
            check(h == row["sha256"], "Image bytes changed")
            check(h not in hashes, f"Repeated image bytes: {path} and {hashes.get(h)}")
            hashes[h] = str(path)
        summary[group] = dict(images=len(rows), references=sum(len(r["captions"]) for r in rows),
                              diagnostic=sample, manifest_sha256=digest(manifest))
    return dict(mode="full" if full else "preflight", sources=SOURCE_HASHES,
                python=platform.python_version(), pillow=PIL.__version__,
                unique_images=len(hashes), groups=summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    target = args.root / ("full.json" if args.full else "preflight.json")
    target.unlink(missing_ok=True)
    result = verify(args.root, args.full)
    save(target, result)
    print(result["mode"], result["unique_images"], "verified images")
