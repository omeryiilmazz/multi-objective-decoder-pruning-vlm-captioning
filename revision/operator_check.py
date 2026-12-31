"""Measure operators before repair on synthetic masks. No VLM scores are computed."""
import json
import numpy as np
import pymoo
from pymoo.core.population import Population
from pymoo.core.problem import Problem
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.crossover.pntx import TwoPointCrossover
from pymoo.operators.mutation.bitflip import BitflipMutation


def inspect(n, pairs=5000):
    np.random.seed(42)
    problem = Problem(n_var=n, xl=0, xu=1, vtype=bool)
    # Complementary parents isolate the effect at sites where the alleles differ.
    parents = np.zeros((2*pairs, n), dtype=bool)
    parents[1::2] = True
    pop = Population.new(X=parents)
    indices = np.arange(2*pairs).reshape(-1, 2)
    data = {}
    for name, op in (("sbx", SBX(prob=.9)), ("two_point", TwoPointCrossover(prob=.9))):
        children = op.do(problem, pop, parents=indices).get("X")
        data[name] = dict(dtype=str(children.dtype), retained_fraction=float(children.mean()))
    for name, op in (("individual", BitflipMutation(prob=.02)),
                     ("per_bit", BitflipMutation(prob=1., prob_var=.02))):
        children = op.do(problem, pop, inplace=False).get("X")
        data[name] = dict(flip_fraction=float((children != parents).mean()))
    return data


if __name__ == "__main__":
    print(json.dumps(dict(pymoo=pymoo.__version__, numpy=np.__version__, pairs=5000,
                          seed=42, probes={n: inspect(n) for n in (12, 18, 24, 32)}), indent=2))
