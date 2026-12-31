"""CPU-only access probe for every weight shard. Avoid logging private URLs."""
import argparse
import sys
from huggingface_hub import HfApi, get_hf_file_metadata, hf_hub_url
from adapters import MODELS


def probe(name):
    spec = MODELS[name]
    info = HfApi().model_info(spec.repo, revision=spec.revision, timeout=30)
    if info.sha != spec.revision:
        raise ValueError("Checkpoint revision mismatch")
    files = [f.rfilename for f in info.siblings if f.rfilename.endswith(".safetensors")]
    if not files:
        raise ValueError("No safetensors weights found")
    total = 0
    for file in files:
        meta = get_hf_file_metadata(hf_hub_url(spec.repo, file, revision=spec.revision), timeout=30)
        if not meta.size:
            raise ValueError("Missing size")
        total += meta.size
    print(f"{name}: metadata available for {len(files)} shards, {total/1e9:.2f} GB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS)
    args = parser.parse_args()
    failed = []
    for name in ([args.model] if args.model else MODELS):
        try:
            probe(name)
        except Exception as e:
            failed.append(name)
            code = getattr(getattr(e, "response", None), "status_code", None)
            print(name, type(e).__name__, code, "Check access and network connectivity.", file=sys.stderr)
    sys.exit(int(bool(failed)))
