"""Check decoder identity and estimate inference costs before any search."""
import argparse
import hashlib
import json
import platform
import time
from dataclasses import asdict
from pathlib import Path
from importlib.metadata import version
import torch

from adapters import MODELS, config, generate, load, masked
from prepare import check, digest, read_image, save, split_ids, parse, SOURCE_HASHES


def manifest(root, group):
    check(group in ("pilot", "proxy", "proxy_alt"), "Only development images allowed")
    path = root / "manifests" / (group + ".json")
    doc = json.loads(path.read_bytes())
    check(not doc["diagnostic"] and doc["dataset"] == "coco" and doc["split"] == group, "Invalid input")
    sources = {}
    for name in ("val", "test"):
        src = root / "sources" / (name + ".json")
        check(digest(src) == SOURCE_HASHES[name], "Changed references")
        sources[name] = parse(src)
    expected = split_ids(sources["val"], sources["test"])[group]
    rows = doc["images"]
    check(expected == [r["id"] for r in rows], "Wrong IDs or order")
    for row in rows:
        ref = sources["val"][row["id"]]
        check(row["captions"] == ref["captions"], "Changed references")
        check(row["path"] == "images/" + group + "/" + ref["file_name"], "Wrong image path")
        check(digest(root / row["path"]) == row["sha256"], "Changed image")
    return rows


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def run_batches(model, processor, name, root, rows, batch_size):
    records = []
    sync()
    if model.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for pos in range(0, len(rows), batch_size):
        part = rows[pos:pos+batch_size]
        images = [read_image(root / r["path"]) for r in part]
        outputs = generate(model, processor, name, images)
        for row, (tokens, caption) in zip(part, outputs, strict=True):
            records.append(dict(image_id=row["id"], tokens=tokens, caption=caption))
    sync()
    seconds = time.perf_counter() - start
    return dict(records=records, seconds=seconds, images_per_second=len(rows)/seconds,
                peak_allocated_bytes=torch.cuda.max_memory_allocated() if model.device.type=="cuda" else None)


def metadata(model, processor, name, batch):
    files = ["adapters.py", "pilot.py", "prepare.py"]
    return dict(checkpoint=asdict(MODELS[name]), batch=batch, python=platform.python_version(),
                device=str(model.device), dtype=str(model.dtype), torch=torch.__version__,
                hardware=torch.cuda.get_device_name() if model.device.type=="cuda" else platform.machine(),
                cuda=torch.version.cuda, transformers=version("transformers"), pillow=version("Pillow"),
                generation=config(model, name).to_dict(),
                image_processor=processor.image_processor.to_dict(),
                source_hashes={f: digest(Path(__file__).with_name(f)) for f in files})


def pilot(model, processor, name, root, folder, batch=2, limit=32):
    rows = manifest(root, "pilot")[:limit]
    out = Path(folder)
    out.mkdir(exist_ok=True, parents=True)
    (out / "passed.json").unlink(missing_ok=True)
    info = metadata(model, processor, name, batch)
    info["images"] = len(rows)
    save(out / "settings.json", info)
    spec = MODELS[name]
    decoder = model.get_submodule(spec.decoder)
    original = getattr(decoder, spec.blocks)
    def run(label):
        result = run_batches(model, processor, name, root, rows, batch)
        save(out / (label + ".json"), result)
        return result["records"]
    def equal(label, actual):
        mismatches = [a["image_id"] for a,b in zip(baseline, actual, strict=True) if a != b]
        check(not mismatches, f"{label} mismatches on {mismatches}")
    run_batches(model, processor, name, root, rows[:batch], batch)
    baseline = run("baseline")
    with masked(model, name, (True,) * spec.depth) as identity:
        equal("keep-all", run("keep_all"))
    low = tuple(i not in spec.low for i in range(spec.depth))
    with masked(model, name, low) as pruned:
        check(pruned["blocks_after"] == spec.depth-len(spec.low), "Wrong depth")
        run("low")
    check(getattr(decoder, spec.blocks) is original, "Stack was not restored")
    equal("restored", run("restored"))
    result = dict(images=len(rows), low=pruned, keep_all=identity, settings=info,
                  pilot_manifest=digest(root / "manifests/pilot.json"))
    save(out / ("passed.json" if limit==32 else "smoke.json"), result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--root", type=Path, default=Path("/workspace/caption_data"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--limit", type=int, choices=range(1,33), default=32)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    check(args.batch > 0, "Batch must be positive")
    manifest(args.root, "pilot")
    device = "cpu" if args.cpu else "cuda"
    check(args.cpu or torch.cuda.is_available(), "GPU missing. Use --cpu only for debugging.")
    model, processor = load(args.model, device, torch.float32 if args.cpu else torch.float16)
    result = pilot(model, processor, args.model, args.root, args.out, args.batch, args.limit)
    print(args.model, "identity and restoration verified on", result["images"], "images")


if __name__ == "__main__":
    main()
