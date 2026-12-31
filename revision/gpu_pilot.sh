#!/usr/bin/env bash
# Run only the pilot. No paid resource is provisioned or shut down here.
set -euo pipefail
cd "$(dirname "$0")"
export HF_HOME="${HF_HOME:-/workspace/hf-cache}"
export TOKENIZERS_PARALLELISM=false
root="${CAPTION_ROOT:-/workspace/caption_data}"
out="${PILOT_ROOT:-/workspace/pilot-results}"
batch="${BATCH_SIZE:-2}"
model="${1:-florence2}"
case "$model" in blip2|instructblip|florence2|paligemma) ;; *) echo "Unknown checkpoint"; exit 2 ;; esac
command -v java >/dev/null || { echo 'Install a Java runtime first'; exit 1; }
python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.cuda.get_device_name())'
python check_access.py --model "$model"
python prepare.py --root "$root" --stage pilot
python pilot.py --model "$model" --batch "$batch" --root "$root" --out "$out/$model"
python estimate.py "$out/$model"
