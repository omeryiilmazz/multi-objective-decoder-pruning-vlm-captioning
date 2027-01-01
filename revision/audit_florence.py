"""Re-decode saved caption tokens without changing the original pilot or loading model weights."""
import json
from pathlib import Path
from transformers import AutoProcessor
from adapters import MODELS, decode_captions, florence_snapshot
from pilot import manifest
from prepare import check, save, digest
from run_search import tokenize, cider


def main():
    root = Path("/workspace/caption_data")
    folder = Path("/workspace/pilot-results/florence2")
    rows = manifest(root, "pilot")
    passed = json.loads((folder / "passed.json").read_text())
    spec = MODELS["florence2"]
    check(passed["pilot_manifest"] == digest(root / "manifests/pilot.json"), "Changed pilot")
    check(passed["settings"]["checkpoint"]["revision"] == spec.revision, "Changed checkpoint")
    processor = AutoProcessor.from_pretrained(florence_snapshot(spec), local_files_only=True,
                                             trust_remote_code=True, use_fast=True)
    refs = tokenize({r["id"]: r["captions"] for r in rows})
    report = {}
    for stage in ("baseline", "low", "keep_all", "restored"):
        source = folder / (stage + ".json")
        old = json.loads(source.read_text())["records"]
        check([r["image_id"] for r in old] == [r["id"] for r in rows], "Wrong pilot IDs")
        decoded = decode_captions(processor, [r["tokens"] for r in old])
        new = [dict(r, caption=c) for r, (_, c) in zip(old, decoded, strict=True)]
        if stage in ("keep_all", "restored"):
            check(new == report["baseline"]["records"], "Identity mismatch")
        empty = [r for r in new if not r["caption"]]
        pads = sum("<pad>" in r["caption"] for r in new)
        recovered = sum(not a["caption"] and bool(b["caption"]) for a,b in zip(old,new))
        print(stage, "empty:", len(empty), "pad:", pads, "recovered:", recovered)
        report[stage] = dict(records=new, source_sha256=digest(source))
        if stage in ("baseline", "low"):
            for r in empty[:3]:
                print("EMPTY", r["image_id"], r["tokens"])
            for r in new[:3]:
                print(r["image_id"], repr(r["caption"]))
            if not empty and not pads:
                score = cider(refs, new)
                print("Diagnostic CIDEr:", round(score, 4))
                report[stage]["diagnostic_cider"] = score
    save(folder.parent / "florence_redecode.json", report)
    print("Audit complete. Original files preserved.")


if __name__ == "__main__":
    main()
