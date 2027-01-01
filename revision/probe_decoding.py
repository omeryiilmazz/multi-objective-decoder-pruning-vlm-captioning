"""Florence pilot only. Vary one generation setting at a time, never retry individual images."""
from contextlib import nullcontext
from pathlib import Path
from uuid import uuid4
import json
import re
import torch
import adapters
from adapters import MODELS, load, masked
from pilot import manifest, metadata, run_batches
from prepare import check, digest, save

NAME = "florence2"
ROOT = Path("/workspace/caption_data")
OLD = Path("/workspace/pilot-results/florence2")


def legacy():
    for path in sorted((Path(__file__).resolve().parents[1] / "notebooks").rglob("*.ipynb")):
        doc = json.loads(path.read_text(encoding="utf-8-sig"))
        code = "\n".join("".join(c["source"]) for c in doc["cells"] if c["cell_type"] == "code")
        if "florence" in path.name.lower() or "microsoft/florence" in code.lower():
            print(path.name, sorted(set(re.findall(
                r"(?i)\b(?:num_beams|no_repeat_ngram_size|max_new_tokens|do_sample|repetition_penalty|beam_size|forced_bos_token_id)\b['\"]?\s*[:=]\s*[\w.]+", code)))[:20])


def main():
    legacy()
    rows = manifest(ROOT, "pilot")
    previous = json.loads((OLD / "passed.json").read_text())
    check(digest(ROOT / "manifests/pilot.json") == previous["pilot_manifest"], "Pilot changed")
    spec = MODELS[NAME]
    out = OLD.parent / ("decoding-" + uuid4().hex[:10])
    print("Output:", out)
    model, processor = load(NAME, "cuda", torch.float16)
    print("Token zero:", processor.tokenizer.convert_ids_to_tokens(0))
    low = tuple(i not in spec.low for i in range(spec.depth))
    initial = adapters.FLORENCE_BEAMS
    try:
        for label, batch, beams in [("greedy",2,1), ("single",1,1), ("beam3",2,3)]:
            adapters.FLORENCE_BEAMS = beams
            save(out / label / "settings.json", metadata(model, processor, NAME, batch))
            run_batches(model, processor, NAME, ROOT, rows[:batch], batch)
            for stage in ("baseline", "low"):
                with (masked(model, NAME, low) if stage == "low" else nullcontext()):
                    result = run_batches(model, processor, NAME, ROOT, rows, batch)
                save(out / label / (stage+".json"), result)
                records = result["records"]
                prior = json.loads((OLD / (stage+".json")).read_text())["records"]
                check([r["image_id"] for r in records] == [r["image_id"] for r in prior], "IDs changed")
                empty = [r["image_id"] for r in records if not r["caption"]]
                fixed = [r for p,r in zip(prior, records) if not p["caption"] and r["caption"]]
                new = sum(bool(p["caption"]) and not r["caption"] for p,r in zip(prior, records))
                print(label, stage, "empty:", empty, "recovered:", len(fixed), "new_empty:", new,
                      "seconds:", round(result["seconds"],2), flush=True)
                for r in fixed[:2]:
                    print(r["image_id"], repr(r["caption"]))
    finally:
        adapters.FLORENCE_BEAMS = initial


if __name__ == "__main__":
    main()
