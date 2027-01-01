"""Run matching pilots in separate directories and compare captions across batch sizes."""
import json
from pathlib import Path
from uuid import uuid4
import torch
from adapters import load, MODELS
from pilot import pilot, manifest
from run_search import tokenize, cider
from prepare import save
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, default="florence2")
    args = parser.parse_args()
    name = args.model
    root = Path("/workspace/caption_data")
    out = Path("/workspace/pilot-results") / (name + "-batch-" + uuid4().hex[:10])
    print("Output:", out, flush=True)
    refs = tokenize({r["id"]: r["captions"] for r in manifest(root, "pilot")})
    model, processor = load(name, "cuda", torch.float16)
    reference = {}
    for batch in (2, 4, 8, 16):
        folder = out / str(batch)
        try:
            result = pilot(model, processor, name, root, folder, batch)
        except torch.cuda.OutOfMemoryError:
            print("Out of memory at batch", batch, "Stopped before larger batches.")
            break
        print("Batch", batch, "beams", result["settings"]["generation"]["num_beams"],
              "identity and restoration passed", flush=True)
        summary = {}
        for stage in ("baseline", "low"):
            raw = json.loads((folder / (stage + ".json")).read_text())
            rows = raw["records"]
            texts = {r["image_id"]: r["caption"] for r in rows}
            ref = reference.setdefault(stage, texts)
            summary[stage] = dict(empty=sum(not c for c in texts.values()),
                pad=sum("<pad>" in c for c in texts.values()),
                changed_vs_batch2=sum(ref[i] != c for i,c in texts.items()),
                seconds=round(raw["seconds"],3), peak_gib=round(raw["peak_allocated_bytes"]/2**30,2),
                cider=round(cider(refs, rows),5))
            print(stage, summary[stage], flush=True)
        save(folder / "comparison.json", summary)
    print("Batch pilot finished.")


if __name__ == "__main__":
    main()
