"""Binary decoder-mask search. The caller supplies a deterministic evaluation function."""
from depth_sampling import depth_masks
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.core.repair import Repair
from pymoo.operators.crossover.pntx import TwoPointCrossover
from pymoo.operators.mutation.bitflip import BitflipMutation
from pymoo.operators.sampling.rnd import BinaryRandomSampling


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True, allow_nan=False, indent=2))
    tmp.replace(path)


class DepthRepair(Repair):
    """One means retained. Restore uniformly chosen blocks before duplicate checks."""
    def _do(self, problem, X, **kwargs):
        if X.dtype != np.bool_:
            raise TypeError("Binary chromosomes required")
        X = X.copy()
        for x in X:
            removed = np.flatnonzero(~x)
            excess = len(removed) - problem.n_var // 2
            if excess > 0:
                x[np.random.choice(removed, excess, replace=False)] = True
        return X


class PositiveDepthRepair(DepthRepair):
    """Reserve the all-retained mask for the external baseline."""
    def _do(self, problem, X, **kwargs):
        X = super()._do(problem, X, **kwargs)
        for x in X:
            if x.all():
                x[np.random.randint(problem.n_var)] = False
        return X


def frontier(rows):
    """Maximize actual total-parameter reduction and proxy CIDEr."""
    def dominates(a, b):
        return (a["drop"] >= b["drop"] and a["cider"] >= b["cider"]
                and (a["drop"] > b["drop"] or a["cider"] > b["cider"]))
    return sorted((b for b in rows if not any(dominates(a, b) for a in rows)),
                  key=lambda x: (x["drop"], x["mask"]))


def select(rows):
    """Nearest ranks of positive, distinct compression levels, ties to lower rank."""
    levels = {}
    for r in frontier(rows):
        if r["drop"] > 0:
            levels.setdefault(r["drop"], r)
    points = list(levels.values())
    if len(points) < 3:
        return {"available": points}
    indices = set(range(len(points)))
    selected = {}
    for label, quantile in zip(("low", "mid", "high"), (.25, .5, .75)):
        target = quantile * (len(points) - 1)
        index = min(indices, key=lambda i: (abs(i - target), i))
        selected[label] = points[index]
        indices.remove(index)
    return selected


def search(evaluate, output, *, context, blocks, method, budget, seed, population=30, balanced=False):
    """Run serially. evaluate(tuple[bool]) returns (whole-model drop fraction, CIDEr).

    Context must identify the actual model, generation settings, references, scoring
    code and proxy. Resume replays proposals from the seed against cached evaluations.
    """
    required = {"checkpoint", "generation", "scorer", "proxy_sha256", "code_version"}
    if not required <= set(context) or not all(context[k] for k in required):
        raise ValueError("Missing experiment identity")
    if method not in ("nsga2", "random", "sensitivity"):
        raise ValueError(method)
    if not 4 <= blocks <= 64 or not 0 < budget <= sum(math.comb(blocks, i) for i in range(blocks//2+1)):
        raise ValueError("Infeasible budget or depth")
    if method == "sensitivity" and budget != blocks + blocks//2 - 1:
        raise ValueError("Sensitivity requires every singleton and one combined mask per higher depth")
    if balanced and (method == "sensitivity" or budget < population or population < blocks//2
                     or budget >= sum(math.comb(blocks,i) for i in range(blocks//2+1))):
        raise ValueError("Balanced mode needs a full population and a feasible positive-depth budget")
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    config = dict(context=context, blocks=blocks, seed=seed, budget=budget,
                  method=method, population=population, crossover=.9, bit_rate=.02)
    if balanced:
        config["sampling"] = "matched_depth_rounds_v1"
    identity = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    path = folder / "evaluations.json"
    old = json.loads(path.read_text()) if path.exists() else {"identity": identity, "rows": []}
    if old["identity"] != identity:
        raise ValueError("Refusing to mix different runs")
    rows = {}
    cached = old["rows"]
    attempts = 0
    progress = []
    rng = random.Random(seed)

    def score(mask):
        nonlocal attempts
        attempts += 1
        if attempts > max(10000, 100 * budget):
            raise RuntimeError("Candidate budget stalled")
        if len(mask) != blocks or mask.count(False) > blocks//2:
            raise ValueError("Invalid mask")
        bits = "".join("1" if v else "0" for v in mask)
        if bits in rows:
            return rows[bits]
        if len(rows) < len(cached):
            row = cached[len(rows)]
            if row["mask"] != bits:
                raise RuntimeError("Replay diverged from saved proposals")
        else:
            state, py_state = np.random.get_state(), random.getstate()
            t = time.perf_counter()
            try:
                drop, cider = map(float, evaluate(mask))
            finally:
                np.random.set_state(state)
                random.setstate(py_state)
            if not 0 <= drop < 1 or not math.isfinite(cider) or (drop == 0) != all(mask):
                raise ValueError("Invalid objectives")
            row = dict(mask=bits, drop=drop, cider=cider, seconds=time.perf_counter()-t)
        rows[bits] = row
        if len(rows) > len(cached):
            write(path, dict(identity=identity, config=config, rows=list(rows.values())))
        return row

    def snapshot():
        progress.append(dict(unique=len(rows), proposals=attempts,
                             front=[r["mask"] for r in frontier(list(rows.values()))]))

    stream = depth_masks(blocks, seed) if balanced else None
    if method == "nsga2":
        sampling = BinaryRandomSampling()
        repair = DepthRepair()
        if balanced:
            sampling = np.asarray([next(stream) for _ in range(population)], dtype=bool)
            repair = PositiveDepthRepair()
        algo = NSGA2(pop_size=population, sampling=sampling,
                     crossover=TwoPointCrossover(prob=.9),
                     mutation=BitflipMutation(prob=1.0, prob_var=.02),
                     repair=repair, eliminate_duplicates=True)
        algo.setup(Problem(n_var=blocks, n_obj=2, vtype=bool), seed=seed,
                   termination=("n_gen", budget + 1))
        while len(rows) < budget:
            candidates = algo.ask()
            if candidates is None or not len(candidates):
                raise RuntimeError("Search stopped short of budget")
            objectives = []
            for x in candidates.get("X"):
                row = score(tuple(map(bool, x)))
                objectives.append([-row["drop"], -row["cider"]])
                if len(rows) == budget:
                    break
            snapshot()
            if len(rows) < budget:
                candidates.set("F", np.asarray(objectives))
                algo.tell(infills=candidates)
    elif method == "random":
        while len(rows) < budget:
            mask = next(stream) if balanced else tuple(bool(rng.getrandbits(1)) for _ in range(blocks))
            if mask.count(False) <= blocks//2:
                before = len(rows)
                score(mask)
                if len(rows) > before and (len(rows) % population == 0 or len(rows) == budget):
                    snapshot()
    else:
        singles = [score(tuple(j != i for j in range(blocks))) for i in range(blocks)]
        order = sorted(range(blocks), key=lambda i: (-singles[i]["cider"], i))
        for k in range(2, blocks//2 + 1):
            score(tuple(j not in order[:k] for j in range(blocks)))
        snapshot()
    archive = list(rows.values())
    result = dict(identity=identity, config=config, unique=len(rows), proposals=attempts,
                  front=frontier(archive), selected=select(archive), progress=progress)
    write(folder / "front.json", result)
    return result
