import unittest
from hv_progress import hv, progress


class HVTests(unittest.TestCase):
    def test_examples(self):
        self.assertAlmostEqual(hv([(0.1,1.4), (0.2,1.2), (0.3,0.9)]), .35)
        self.assertAlmostEqual(hv([(0.1,1.3), (0.2,1.), (0.3,0.6)]), .29)

    def test_overlap(self):
        self.assertAlmostEqual(hv([(0,3),(.3,0),(.1,.4),(.2,.9),(.2,.9),(.2,.7)]), .18)
        with self.assertRaises(ValueError):
            hv([(.1,float("nan"))])

    def test_curve(self):
        data = dict(identity="test", config=dict(blocks=4, budget=3, method="random", seed=42),
                    rows=[dict(mask=m, drop=x, cider=y, seconds=1) for m,x,y in
                          [("0111",.1,1.),("1011",.1,.8),("0011",.2,.9)]])
        result = progress(data, 2)
        self.assertTrue(result["complete"])
        self.assertEqual([r["unique"] for r in result["curve"]], [2,3])
        self.assertAlmostEqual(result["curve"][-1]["hv"], .19)
        data["rows"][2]["mask"] = "0111"
        with self.assertRaises(ValueError):
            progress(data)
