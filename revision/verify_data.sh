#!/usr/bin/env bash
# Validate all images and references. No model or search runs.
set -euo pipefail
cd "$(dirname "$0")"
export HF_HOME=/workspace/hf-cache HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false
root="${CAPTION_ROOT:-/workspace/caption_data}"
for stage in pilot search confirm final nocaps; do
    echo "Checking $stage"
    case "$stage" in
        pilot) groups="pilot" ;;
        search) groups="proxy proxy_alt ranking" ;;
        confirm) groups="confirmation" ;;
        final) groups="test" ;;
        nocaps) groups="nocaps" ;;
    esac
    for group in $groups; do
        if [[ ! -s "$root/manifests/$group.json" || ! -d "$root/images/$group" ]]; then
            python -u prepare.py --root "$root" --stage "$stage" --workers 8
            break
        fi
    done
done
python -u verify.py --root "$root" --full
python -c 'import json,sys; n=json.load(open(sys.argv[1]))["unique_images"]; sys.exit(0 if n==11432 else "Unexpected dataset size")' "$root/full.json"
echo "ALL DATASET CHECKS COMPLETED"
