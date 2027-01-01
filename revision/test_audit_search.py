import json
import unittest
import numpy as np
from audit_search import score_counts, suffix


class AuditTests(unittest.TestCase):
    def test_numpy_score_serialization(self):
        rows = [dict(image_id=i, caption=c) for i,c in enumerate(["", ".", "cat"])]
        counts = score_counts(rows, {0:[""],1:[""],2:["cat"]}, np.array([0.,0.,1.]))
        self.assertEqual(json.loads(json.dumps(counts)), dict(nonzero_empty=0, ptb_empty=2,
                                                               ptb_only=1, nonzero_ptb_empty=0))

    def test_newline_preserved(self):
        prefix = [50265]*32 + [2]
        self.assertEqual(suffix(prefix+[50118,1,1], prefix, 1), [50118])
        with self.assertRaises(ValueError):
            suffix([2,50118], prefix, 1)
