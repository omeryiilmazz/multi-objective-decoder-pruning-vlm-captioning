#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
root="${1:-/workspace/caption_data}"
python -m unittest test_prepare -q
run() { python prepare.py --root "$root" --workers 8 --stage "$@"; }
run audit
run pilot
run proxy
run search --sample 16
run confirm --sample 16
run final --sample 32
run nocaps --sample 32
python verify.py --root "$root"
