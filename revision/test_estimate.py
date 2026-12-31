import tempfile
import unittest
from pathlib import Path
from prepare import save
from estimate import estimate


class CostTests(unittest.TestCase):
    def test_sizing_and_gate(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            info = dict(images=32, settings=dict(device="cuda:0", checkpoint=dict(repo="fixture")))
            save(path / "passed.json", info)
            for stage in ("baseline", "keep_all", "low", "restored"):
                save(path/(stage+".json"), dict(seconds=32, records=list(range(32)), peak_allocated_bytes=2**30))
            self.assertEqual(estimate(path, 18, 2)["estimated_usd"], 2)
            save(path/"restored.json", dict(records=list(range(1,33))))
            with self.assertRaises(ValueError):
                estimate(path, 18, 2)
