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


def score_counts(records, predictions, scores):
    # Count Python integers, not NumPy Boolean scalars from per-image CIDEr.
    counts = Counter()
    for row, score in zip(records, scores, strict=True):
        blank = not row["caption"].strip()
        ptb_blank = not predictions[row["image_id"]][0].strip()
        nonzero = abs(float(score)) > 1e-10
        counts["nonzero_empty"] += int(blank and nonzero)
        counts["ptb_empty"] += int(ptb_blank)
        counts["ptb_only"] += int(ptb_blank and not blank)
        counts["nonzero_ptb_empty"] += int(ptb_blank and nonzero)
    return dict(counts)


def suffix(ids, prefix, pad):
    if not prefix or ids[:len(prefix)] != prefix:
        raise ValueError("Unexpected BLIP-2 input prefix")
    end = len(ids)
    while end > len(prefix) and ids[end-1] == pad:
        end -= 1
    return ids[len(prefix):end]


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
    processor = AutoProcessor.from_pretrained(repo, revision=rev, local_files_only=True, use_fast=False)
    tok = processor.tokenizer
    prefix = [tok.convert_tokens_to_ids("<image>")] * int(processor.num_query_tokens) + [tok.bos_token_id]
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
        stats.update(score_counts(rec, preds, each))
        stats["generated_mismatch"] = 0
        stats["special_only"] = 0
        for r in rec:
            txt = r["caption"]
            generated = suffix(r["tokens"], prefix, tok.pad_token_id)
            cleaned = tok.decode(generated, skip_special_tokens=True).strip()
            stats["generated_mismatch"] += int(cleaned != txt)
            if not txt.strip():
                prefixes[tuple(generated[:6])] += 1
                stats["special_only"] += int(set(generated) <= set(tok.all_special_ids))
            label = ("empty" if not txt.strip() else "replacement" if "\ufffd" in txt
                     else "ptb_only" if not preds[r["image_id"]][0].strip() else None)
            if label and label not in examples:
                examples[label] = dict(candidate=i, image_id=r["image_id"], tokens=generated,
                                       raw=tok.decode(generated,skip_special_tokens=False)[:120])
        report.append(dict(index=i,mask=mask,removed=mask.count("0"),on_front=mask in front,
                           cider=row["cider"],**stats))
    print("Removed | masks | empty/total | masks with blanks | U+FFFD captions")
    for k in sorted({r["removed"] for r in report}):
        group=[r for r in report if r["removed"]==k]
        print(k,len(group),str(sum(r["empty"] for r in group))+"/"+str(len(group)*len(images)),
              sum(r["empty"]>0 for r in group),sum(r["replacement"] for r in group),sep=" | ")
    print("Mask totals:",len(report),"fully blank:",sum(r["empty"]==len(images) for r in report))
    print("Front masks:",len(front),"with blanks:",sum(r["on_front"] and r["empty"]>0 for r in report))
    for key in ("empty","special_only","ptb_empty","replacement","mismatch","generated_mismatch","nonzero_empty","ptb_only","nonzero_ptb_empty"):
        print(key,sum(r[key] for r in report))
    for r in report:
        if r["on_front"]:
            print("FRONT", r["index"], "removed", r["removed"], "CIDEr", round(r["cider"],5),
                  "empty", r["empty"], "PTB empty", r["ptb_empty"], "replacement", r["replacement"])
    print("Blank generated prefixes:",prefixes.most_common(5))
    print("Examples:",json.dumps(examples,ensure_ascii=True))
    target = args.folder/"caption_audit.json"
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(dict(identity=archive["identity"],masks=report,examples=examples,
                                    blank_prefixes=prefixes.most_common()),indent=2,allow_nan=False))
    temp.replace(target)
    print("All candidate CIDEr scores reproduced. Report:",target)


if __name__ == "__main__":
    main()
