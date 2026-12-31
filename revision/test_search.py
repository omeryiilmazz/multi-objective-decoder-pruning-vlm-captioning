from pathlib import Path
import tempfile
import unittest
import json
import numpy as np
from pymoo.core.population import Population
from pymoo.core.problem import Problem
from search import BitflipMutation, DepthRepair, search, select


def fixture(mask):
    return mask.count(False)/20, sum((j+1) for j,x in enumerate(mask) if x)/78


class SearchTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.cfg = dict(context=dict(checkpoint="toy", generation="fixed", scorer="toy",
                                     proxy_sha256="fixture", code_version="test"),
                        blocks=12, seed=42, budget=70, method="nsga2")

    def test_binary_mutation(self):
        np.random.seed(42)
        pop = Population.new(X=np.zeros((10000, 12), dtype=bool))
        rate = BitflipMutation(prob=1., prob_var=.02).do(Problem(n_var=12), pop).get("X").mean()
        self.assertAlmostEqual(rate, .02, delta=.002)

    def test_repair_idempotence(self):
        a = DepthRepair()
        problem = Problem(n_var=12)
        x = a._do(problem, np.zeros((30, 12), dtype=bool))
        self.assertTrue((x.sum(axis=1) == 6).all())
        self.assertTrue(np.array_equal(x, a._do(problem, x)))

    def test_mask_identity(self):
        for method in ("nsga2", "random", "sensitivity"):
            cfg = {**self.cfg, "method": method, "budget": 17 if method=="sensitivity" else 70}
            seen = []
            def evaluate(mask):
                seen.append(mask)
                return fixture(mask)
            run = search(evaluate, self.root/method, **cfg)
            self.assertEqual(run["unique"], cfg["budget"])
            self.assertEqual(len(set(seen)), len(seen))
            rows = json.loads((self.root/method/"evaluations.json").read_text())["rows"]
            for row, mask in zip(rows, seen, strict=True):
                self.assertEqual(tuple(x=="1" for x in row["mask"]), mask)
                self.assertEqual((row["drop"],row["cider"]), fixture(mask))

    def test_resume(self):
        called = []
        def interrupt(mask):
            if len(called) == 35:
                raise InterruptedError
            called.append(mask)
            return fixture(mask)
        with self.assertRaises(InterruptedError):
            search(interrupt, self.root, **self.cfg)
        result = search(fixture, self.root, **self.cfg)
        other = search(fixture, self.root/"fresh", **self.cfg)
        self.assertEqual(result["progress"], other["progress"])
        with self.assertRaises(ValueError):
            search(fixture, self.root, **{**self.cfg, "seed":43})

    def test_selection(self):
        rows = [dict(mask=str(i), drop=i/10, cider=10-i) for i in range(7)]
        self.assertEqual([v["mask"] for v in select(rows).values()], ["2","3","5"])
        self.assertEqual(len(select(rows[:3])["available"]),2)
