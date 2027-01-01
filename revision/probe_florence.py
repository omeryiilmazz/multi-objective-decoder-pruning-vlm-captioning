"""Check raw Florence logits on the fixed pilot without changing any pilot output."""
import gc
import json
from contextlib import nullcontext
from pathlib import Path
from uuid import uuid4

import torch

from adapters import MODELS, generate, load, masked
from pilot import manifest, metadata
from prepare import check, digest, read_image, save

NAME = "florence2"
ROOT = Path("/workspace/caption_data")
OLD = Path("/workspace/pilot-results/florence2")


def summarize(tokens, flags, eos):
    # The initial decoder token may itself be EOS. Ignore steps after completion.
    active = tokens[1:]
    if eos in active:
        active = active[:active.index(eos) + 1]
    check(len(active) <= len(flags), "Incomplete logit trace")
    return next((i for i, flag in enumerate(flags[:len(active)], 1) if flag), None)


@torch.inference_mode()
def probe(dtype, rows, out):
    model, processor = load(NAME, "cuda", dtype)
    spec = MODELS[NAME]
    eos = processor.tokenizer.eos_token_id
    trace = []

    def monitor(module, inputs, output):
        trace.append(~torch.isfinite(output.logits[:, -1, :]).all(dim=-1))

    hook = model.language_model.register_forward_hook(monitor)
    save(out / "settings.json", metadata(model, processor, NAME, 2))
    try:
        for stage in ("baseline", "low"):
            prior = json.loads((OLD / (stage + ".json")).read_text())["records"]
            check([r["id"] for r in rows] == [r["image_id"] for r in prior], "Wrong prior IDs")
            mask = tuple(i not in spec.low for i in range(spec.depth))
            records = []
            with (masked(model, NAME, mask) if stage == "low" else nullcontext()):
                for start in range(0, len(rows), 2):
                    part = rows[start:start+2]
                    trace.clear()
                    preds = generate(model, processor, NAME, [read_image(ROOT / r["path"]) for r in part])
                    check(len(trace) == len(preds[0][0])-1, "Unexpected logit trace length")
                    flags = torch.stack(trace, dim=1).cpu().tolist()
                    for row, (ids, text), steps in zip(part, preds, flags, strict=True):
                        records.append(dict(image_id=row["id"], tokens=ids, caption=text,
                                            first_nonfinite_step=summarize(ids, steps, eos)))
            empty = [r["image_id"] for r in records if not r["caption"]]
            bad = [r["image_id"] for r in records if r["first_nonfinite_step"] is not None]
            same = sum(a["tokens"] == b["tokens"] for a,b in zip(records, prior, strict=True))
            save(out / (stage + ".json"), dict(records=records, empty=empty, nonfinite=bad))
            print(dtype, stage, "empty:", len(empty), "nonfinite:", len(bad),
                  "both:", len(set(empty) & set(bad)), "prior_token_matches:", same, flush=True)
            if empty:
                print("Empty IDs:", empty)
    finally:
        hook.remove()


if __name__ == "__main__":
    import adapters
    adapters.FLORENCE_BEAMS = 1  # Reproduce the original greedy diagnostic.
    pilot = manifest(ROOT, "pilot")
    passed = json.loads((OLD / "passed.json").read_text())
    check(passed["pilot_manifest"] == digest(ROOT / "manifests/pilot.json"), "Different pilot")
    check(passed["settings"]["batch"] == 2 and passed["settings"]["dtype"] == "torch.float16",
          "Expected the original FP16 batch-2 pilot")
    folder = OLD.parent / ("precision-" + uuid4().hex[:10])
    print("Diagnostic output:", folder)
    for precision in (torch.float16, torch.float32, torch.bfloat16):
        if precision == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            continue
        probe(precision, pilot, folder / str(precision))
        gc.collect()
        torch.cuda.empty_cache()
    print("Precision probe complete.")
