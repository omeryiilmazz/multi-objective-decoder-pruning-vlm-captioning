import unittest
from types import SimpleNamespace
from instruct_worker import install_decode_policy


class Batch(list):
    def tolist(self):
        return list(self)


class DecodeTests(unittest.TestCase):
    def setUp(self):
        def decode(rows, **kwargs):
            if any(t not in (0, 1, 4) for row in rows for t in row):
                raise IndexError("piece id is out of range.")
            return [str(row) for row in rows]
        tok = SimpleNamespace(get_vocab=lambda: {"a": 0, "b": 1, "extra": 4},
                              all_special_ids=[4], sp_model=SimpleNamespace(get_piece_size=lambda: 2))
        self.processor = SimpleNamespace(tokenizer=tok, batch_decode=decode)
        install_decode_policy(self.processor, 6)

    def test_mixed(self):
        rows = Batch([[1], [5], [4]])
        self.assertEqual(self.processor.batch_decode(rows, skip_special_tokens=True),
                         ["[1]", "", "[4]"])
        self.assertEqual(rows[1], [5])

    def test_valid(self):
        self.assertEqual(self.processor.batch_decode(Batch([[0], [4]])), ["[0]", "[4]"])

    def test_invalid_model_ids(self):
        for t in (-1, 6):
            with self.assertRaises(IndexError):
                self.processor.batch_decode(Batch([[t]]))
