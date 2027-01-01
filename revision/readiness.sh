#!/usr/bin/env bash
# Run a separate diagnostic only after data validation.
set -euo pipefail
cd "$(dirname "$0")"
export HF_HOME=/workspace/hf-cache HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false
root=/workspace/caption_data
pilot="${BLIP2_PILOT:?Set BLIP2_PILOT to the batch-16 pilot directory}"
test -f "$pilot/passed.json" || { echo "Missing BLIP-2 batch-16 pilot: $pilot"; exit 1; }
python -m unittest -q test_hv_progress test_search
python -u verify.py --root "$root" --full
python -c 'import json,sys; n=json.load(open(sys.argv[1]))["unique_images"]; sys.exit(0 if n==11432 else "Unexpected dataset size")' "$root/full.json"
mkdir -p /workspace/diagnostics
out=$(mktemp -d /workspace/diagnostics/blip2-XXXXXXXX)
echo "Diagnostic output: $out"
# 30 initial proposals plus at least two new masks from the offspring stage.
start=$SECONDS
python -u run_search.py --model blip2 --pilot "$pilot" --out "$out" --root "$root" \
    --batch 16 --group proxy --method nsga2 --budget 32 --seed 9157
echo "Search wall seconds including loading: $((SECONDS-start))"
python hv_progress.py "$out"
python - "$out" <<'PY'
import json, sys
from pathlib import Path
folder = Path(sys.argv[1])
rows = json.loads((folder/"evaluations.json").read_text())["rows"]
if len(rows) != 32:
    raise ValueError("Incomplete diagnostic")
empty = pads = 0
for row in rows:
    doc = json.loads((folder/"candidates"/(row["mask"]+".json")).read_text())
    if doc["mask"] != row["mask"] or len(doc["records"]) != 200:
        raise ValueError("Invalid candidate")
    empty += sum(not r["caption"].strip() for r in doc["records"])
    pads += sum("<pad>" in r["caption"] for r in doc["records"])
print("Mean evaluation seconds including scoring:", round(sum(r["seconds"] for r in rows)/len(rows),3))
print("Empty captions:", empty, "Pad artifacts:", pads, "of", len(rows)*200)
print("DIAGNOSTIC COMPLETE. No production search launched.")
PY
