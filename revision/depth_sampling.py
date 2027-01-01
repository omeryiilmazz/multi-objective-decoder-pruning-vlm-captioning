"""Sample nonempty pruning masks in shuffled rounds over available depths."""
from math import comb
from random import Random


def depth_masks(blocks, seed):
    rng = Random(seed)
    seen = {k:set() for k in range(1, blocks//2+1)}
    while seen:
        depths = list(seen)
        rng.shuffle(depths)
        for k in depths:
            for _ in range(10000):
                removed = frozenset(rng.sample(range(blocks), k))
                if removed not in seen[k]:
                    break
            else:
                raise RuntimeError("Unable to draw an unseen mask")
            seen[k].add(removed)
            if len(seen[k]) == comb(blocks, k):
                del seen[k]
            yield tuple(i not in removed for i in range(blocks))
