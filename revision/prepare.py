"""Prepare disjoint image-caption splits. No model weights or GPU required."""
import argparse
import hashlib
import json
import random
import re
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = Path(__file__).resolve().parent
SFR = "https://storage.googleapis.com/sfr-vision-language-research/datasets/"
NOCAPS = "https://drive.google.com/uc?export=download&id=1zrsLhT94nazJ5h-LleHsU4AojHBqpcA0"
SEED = 20261231
SOURCE_HASHES = {'test': 'bb18f0d9d79c27c9c6e0d761645835ea9ac110f95e056b2279b54f6d132229a2',
                 'val': 'e82b3139b7277b06458f9cfd214b3307247b4c0283453acc47ba5356d4b489fd',
                 'nocaps': '2e8071fcd1fa512ce119b56c6fe6af2fc2105f25f0fffafe7032c8c9217c32f6'}


def check(test, message):
    if not test:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def legacy_proxy():
    file = BASE.parent / "data/proxy_coco_200/proxy_coco_200_image_ids.txt"
    return set(map(int, file.read_text().split()))


def id_digest(ids):
    return hashlib.sha256("".join(f"{i}\n" for i in sorted(ids)).encode()).hexdigest()


ARCHIVED_TEST_HASH = "d20da3dd48646d91a7ff7837c1c1f591d52c75e72921b2fd7f6854dc1093339f"


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf8")
    tmp.replace(path)


def fetch(path, urls, validate):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        try:
            validate(path)
            return "cached"
        except (ValueError, OSError, SyntaxError):
            pass
    tmp = path.with_suffix(".part")
    errors = []
    for attempt in range(3):
        for url in urls:
            try:
                with urllib.request.urlopen(url, timeout=35) as src, tmp.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                validate(tmp)
                tmp.replace(path)
                return url
            except Exception as exc:
                errors.append(str(exc))
                tmp.unlink(missing_ok=True)
        time.sleep(2 ** attempt)
    raise RuntimeError(f"Failed to retrieve {path}: {errors[-3:]}")


def parse(path, nocaps=False):
    data = json.loads(path.read_bytes())
    items = {}
    for row in data["images"]:
        i = int(row["id"])
        check(i not in items, f"Duplicate image ID {i}")
        if nocaps:
            oid = str(row["open_images_id"]).lower()
            check(re.fullmatch("[0-9a-f]{16}", oid), "Invalid Open Images ID")
            name = oid + ".jpg"
        else:
            name = f"COCO_val2014_{i:012}.jpg"
        items[i] = dict(id=i, file_name=name, captions=[])
    for a in data["annotations"]:
        cap = a["caption"]
        check(isinstance(cap, str) and cap.strip(), "Empty reference")
        items[int(a["image_id"])]["captions"].append(cap)
    check(len(items) == (4500 if nocaps else 5000), "Unexpected dataset size")
    check(len(set(x['file_name'] for x in items.values())) == len(items), "Repeated image")
    check(all(len(x["captions"]) == 10 if nocaps else len(x["captions"]) >= 5
              for x in items.values()), "Check reference counts")
    return items


def split_ids(val, test, seed=SEED):
    check(len(val) == len(test) == 5000, "Incorrect COCO split size")
    check(not set(val).intersection(test), "COCO validation/test overlap")
    check(id_digest(test) == ARCHIVED_TEST_HASH, "Test IDs differ from archived COCO predictions")
    check(len(legacy_proxy()) == 200 and legacy_proxy() <= set(test), "Legacy proxy mismatch")
    ordered = sorted(val)
    random.Random(seed).shuffle(ordered)
    return dict(pilot=ordered[:32], proxy=ordered[32:232], proxy_alt=ordered[232:432],
                ranking=ordered[432:932], confirmation=ordered[932:1932],
                test=sorted(test))


def urls(name, nc):
    if nc:
        return ["https://open-images-dataset.s3.amazonaws.com/validation/" + name,
                "https://s3.amazonaws.com/open-images-dataset/validation/" + name]
    return ["https://s3.amazonaws.com/images.cocodataset.org/val2014/" + name,
            "https://images.cocodataset.org/val2014/" + name]


def read_image(path):
    """Decode the primary frame, including JPEG-compatible multi-picture files."""
    from PIL import Image
    with Image.open(path) as im:
        check(im.format in ("JPEG", "MPO"), f"Invalid image format: {im.format}")
        im.seek(0)
        im.load()
        return im.convert("RGB")


def image_check(path):
    read_image(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("experiment_data"))
    parser.add_argument("--stage", choices=["audit", "pilot", "proxy", "search", "confirm", "final", "nocaps"], default="audit")
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 17))
    parser.add_argument("--sample", type=int, help="Download a diagnostic subset only, never a full manifest")
    args = parser.parse_args()
    if args.sample is not None:
        check(args.sample > 0, "Sample size must be positive")
    root = args.root
    nc = args.stage == "nocaps"
    sources = {}
    def metadata(label, url):
        path = root / "sources" / (label + ".json")
        fetch(path, [url], lambda p: parse(p, nc))
        check(digest(path) == SOURCE_HASHES[label], f"Changed source bytes for {label}. Inspect before reuse.")
        sources[label] = dict(expected_source=url, sha256=digest(path))
        return parse(path, nc)
    if nc:
        data = metadata("nocaps", NOCAPS)
        groups = {"nocaps": sorted(data)}
    else:
        val = metadata("val", SFR + "coco_karpathy_val_gt.json")
        test = metadata("test", SFR + "coco_karpathy_test_gt.json")
        groups = split_ids(val, test)
        data = {**val, **test}
        save(root / "split_ids.json", {"seed": SEED, "ids": groups, "sources": sources,
             "legacy_proxy_overlap": 200, "new_proxy_test_overlap": 0})
        print("Validated COCO split IDs. New search/test overlap: 0.")
    selected = {"audit": [], "proxy": ["proxy", "proxy_alt"], "pilot": ["pilot"], "search": ["proxy", "proxy_alt", "ranking"],
                "confirm": ["confirmation"], "final": ["test"], "nocaps": ["nocaps"]}[args.stage]
    for group in selected:
        ids = groups[group]
        if args.sample:
            ids = random.Random(SEED).sample(ids, args.sample)
        manifest = root / ("diagnostics" if args.sample else "manifests") / (group + ".json")
        manifest.unlink(missing_ok=True)
        def prepare(i):
            row = data[i]
            path = root / "images" / group / row["file_name"]
            used = fetch(path, urls(path.name, nc), image_check)
            return dict(**row, path=str(path.relative_to(root)), sha256=digest(path), source=used)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            records = list(pool.map(prepare, ids))
        check(len(set(r["sha256"] for r in records)) == len(records), "Duplicate image bytes within split")
        save(manifest, dict(split=group, diagnostic=bool(args.sample), dataset="nocaps" if nc else "coco",
                            sources=sources, images=records))
        print(f"Verified {len(records)} images and references: {manifest}")


if __name__ == "__main__":
    main()
