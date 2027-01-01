"""Paired BLIP-2 control on the original diagnostic proxy. Never modify search files."""
import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from uuid import uuid4


def validate_mask(bits, depth):
    if len(bits) != depth or set(bits) - set("01") or 2 * bits.count("0") > depth:
        raise ValueError("Invalid archived mask")
    return tuple(c == "1" for c in bits)


def compare(records, prior):
    if [r["image_id"] for r in records] != [r["image_id"] for r in prior]:
        raise ValueError("Image order changed")
    return {k + "_changed": sum(a[k] != b[k] for a,b in zip(records, prior, strict=True))
            for k in ("tokens", "caption")}


def main():
    import torch
    from adapters import MODELS, load, masked
    from pilot import manifest, metadata, run_batches
    from prepare import save, digest, check
    from run_search import tokenize, Cider
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--root", type=Path, default=Path("/workspace/caption_data"))
    args = ap.parse_args()
    old = args.folder
    archive = json.loads((old/"evaluations.json").read_text())
    cfg = archive["config"]
    ctx = cfg["context"]
    name = "blip2"
    spec = MODELS[name]
    check(ctx["checkpoint"] == spec.repo+"@"+spec.revision and cfg["seed"] == 9157
          and len(archive["rows"]) == 32, "Expected the original 32-mask BLIP-2 diagnostic")
    rows = manifest(args.root, "proxy")
    check(len(rows)==200 and digest(args.root/"manifests/proxy.json")==ctx["proxy_sha256"],
          "Proxy changed")
    refs = tokenize({r["id"]:r["captions"] for r in rows})
    batch = 16
    model, processor = load(name, "cuda", torch.float16)
    info = metadata(model, processor, name, batch)
    check(json.loads(json.dumps(info)) == ctx["generation"], "Generation settings changed")
    out = old.parent / ("blip2-control-" + uuid4().hex[:10])
    print("Output:",out,flush=True)
    save(out/"settings.json",dict(source=archive["identity"],generation=info))
    low = tuple(i not in spec.low for i in range(spec.depth))
    conditions = [("baseline",None,None),("pilot_low",low,None)]
    for index in (1,25):
        entry = archive["rows"][index-1]
        bits = entry["mask"]
        previous = json.loads((old/"candidates"/(bits+".json")).read_text())
        check(previous["mask"] == bits, "Mask changed")
        conditions.append((f"candidate_{index}",validate_mask(bits,spec.depth),previous))
    conditions.append(("restored",None,None))
    summary = {}
    for label, mask, previous in conditions:
        with (masked(model,name,mask) if mask is not None else nullcontext()):
            result = run_batches(model,processor,name,args.root,rows,batch)
        records = result["records"]
        check([r["image_id"] for r in records]==[r["id"] for r in rows],"Missing predictions")
        preds = tokenize({r["image_id"]:[r["caption"]] for r in records})
        score = float(Cider().compute_score(refs,preds)[0])
        stats = dict(removed=mask.count(False) if mask else 0, cider=round(score,6),
                     empty=sum(not r["caption"].strip() for r in records),
                     ptb_empty=sum(not x[0].strip() for x in preds.values()),
                     replacement=sum("\ufffd" in r["caption"] for r in records))
        if previous is not None:
            stats.update(compare(records,previous["records"]))
            stats["cider_delta"] = round(score-previous["cider"],9)
        if label == "baseline":
            baseline = records
        if label == "restored":
            stats.update(compare(records,baseline))
        print(label,stats,flush=True)
        save(out/(label+".json"),dict(mask=mask,stats=stats,**result))
        summary[label] = stats
    save(out/"summary.json",summary)
    print("CONTROL COMPLETE. No search launched.")


if __name__ == "__main__":
    main()
