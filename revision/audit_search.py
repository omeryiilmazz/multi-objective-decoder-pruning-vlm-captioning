"""Audit saved BLIP-2 tokens and CIDEr without generating captions or editing the archive."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import hashlib


def read(path):
    return json.loads(path.read_bytes())


def summarize(records, tokenizer):
    texts = [r["caption"] for r in records]
    decoded = tokenizer.batch_decode([r["tokens"] for r in records], skip_special_tokens=True)
    blank = [r for r in records if not r["caption"].strip()]
    special = set(tokenizer.all_special_ids)
    return dict(empty=len(blank), replacement=sum("\ufffd" in s for s in texts),
                special_only=sum(set(r["tokens"]) <= special for r in blank),
                mismatch=sum(c.strip()!=s for c,s in zip(decoded,texts,strict=True)),
                distinct_nonempty=len({s for s in texts if s.strip()}))


def main():
    from transformers import AutoProcessor
    from run_search import tokenize
    from pycocoevalcap.cider.cider import Cider
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder",type=Path)
    ap.add_argument("--root",type=Path,default=Path("/workspace/caption_data"))
    args = ap.parse_args()
    archive = read(args.folder/"evaluations.json")
    result = read(args.folder/"front.json")
    cfg = archive["config"]
    context = cfg["context"]
    if result["identity"] != archive["identity"] or len(archive["rows"]) != cfg["budget"]:
        raise ValueError("Incomplete or inconsistent run")
    repo, rev = context["checkpoint"].split("@")
    if repo != "Salesforce/blip2-opt-2.7b":
        raise ValueError("Expected the BLIP-2 diagnostic")
    tok = AutoProcessor.from_pretrained(repo, revision=rev, local_files_only=True, use_fast=False).tokenizer
    path = args.root/"manifests/proxy.json"
    if hashlib.sha256(path.read_bytes()).hexdigest() != context["proxy_sha256"]:
        raise ValueError("Proxy manifest changed")
    images = read(path)["images"]
    refs = tokenize({r["id"]:r["captions"] for r in images})
    front = {r["mask"] for r in result["front"]}
    report, examples, prefixes = [], {}, Counter()
    for i,row in enumerate(archive["rows"],1):
        mask = row["mask"]
        doc = read(args.folder/"candidates"/(mask+".json"))
        rec = doc["records"]
        if (mask!=doc["mask"] or mask.count("0")*2>cfg["blocks"] or
                [r["image_id"] for r in rec]!=[r["id"] for r in images]):
            raise ValueError("Invalid candidate or image order")
        stats = summarize(rec,tok)
        preds = tokenize({r["image_id"]:[r["caption"]] for r in rec})
        score, each = Cider().compute_score(refs,preds)
        if not math.isclose(score,row["cider"],abs_tol=1e-8):
            raise ValueError(f"CIDEr mismatch at candidate {i}")
        stats["nonzero_empty"] = sum(not r["caption"].strip() and abs(v)>1e-10
                                     for r,v in zip(rec,each,strict=True))
        stats["ptb_empty"] = sum(not vals[0].strip() for vals in preds.values())
        for r in rec:
            txt = r["caption"]
            if not txt.strip():
                prefixes[tuple(r["tokens"][:6])] += 1
            label = "empty" if not txt.strip() else "replacement" if "\ufffd" in txt else None
            if label and label not in examples:
                examples[label] = dict(candidate=i,image_id=r["image_id"],tokens=r["tokens"],
                                       raw=tok.decode(r["tokens"],skip_special_tokens=False)[:180])
        report.append(dict(index=i,mask=mask,removed=mask.count("0"),on_front=mask in front,
                           cider=row["cider"],**stats))
    print("Removed | masks | empty/total | masks with blanks | U+FFFD captions")
    for k in sorted({r["removed"] for r in report}):
        group=[r for r in report if r["removed"]==k]
        print(k,len(group),str(sum(r["empty"] for r in group))+"/"+str(len(group)*len(images)),
              sum(r["empty"]>0 for r in group),sum(r["replacement"] for r in group),sep=" | ")
    print("Mask totals:",len(report),"fully blank:",sum(r["empty"]==len(images) for r in report))
    print("Front masks:",len(front),"with blanks:",sum(r["on_front"] and r["empty"]>0 for r in report))
    for key in ("empty","special_only","ptb_empty","replacement","mismatch","nonzero_empty"):
        print(key,sum(r[key] for r in report))
    print("Common blank token prefixes:",prefixes.most_common(3))
    print("Examples:",json.dumps(examples,ensure_ascii=True))
    target = args.folder/"caption_audit.json"
    target.write_text(json.dumps(dict(identity=archive["identity"],masks=report,examples=examples),indent=2))
    print("All candidate CIDEr scores reproduced. Report:",target)


if __name__ == "__main__":
    main()
