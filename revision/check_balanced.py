"""CPU dry run only. Synthetic objectives are not caption scores."""
from collections import Counter
from itertools import islice
from pathlib import Path
import tempfile
from depth_sampling import depth_masks


def require(ok):
    if not ok:
        raise RuntimeError("Sampling invariant failed")


def validate(masks, n):
    require(len(masks) == len(set(masks)) == 300)
    require(all(len(m)==n and 1 <= m.count(False) <= n//2 for m in masks))
    hist = Counter(m.count(False) for m in masks[:30])
    require(len(hist)==n//2 and max(hist.values())-min(hist.values())<=1)
    return sorted(hist.values())


def dry_run():
    from search import search
    context = dict(checkpoint="toy", generation="toy", scorer="toy",
                   proxy_sha256="fixture", code_version="dry_run")
    with tempfile.TemporaryDirectory() as tmp:
        for n in (12,18,24,32):
            for seed in (42,43,44):
                starts = []
                for method in ("nsga2","random"):
                    observed = []
                    def evaluate(mask):
                        observed.append(mask)
                        return mask.count(False)/(2*n), sum((i+1)*v for i,v in enumerate(mask))/(n*n)
                    folder = Path(tmp)/str(n)/str(seed)/method
                    result = search(evaluate, folder, context=context, blocks=n, method=method,
                                    budget=300, seed=seed, balanced=True)
                    validate(observed,n)
                    require(result["unique"] == 300)
                    starts.append(observed[:30])
                require(starts[0]==starts[1])
                print("PASS",n,"blocks, seed",seed,"matched start, 300 masks per method",flush=True)
    print("CPU DRY RUN PASSED")


if __name__ == "__main__":
    dry_run()
