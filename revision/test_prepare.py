import json
import tempfile
import unittest
from pathlib import Path
from prepare import fetch, image_check, legacy_proxy, id_digest, parse, split_ids


class DataTests(unittest.TestCase):
    def setUp(self):
        from unittest.mock import patch
        self.test = set(range(5000)) | legacy_proxy()
        self.test = legacy_proxy() | set(sorted(self.test - legacy_proxy())[:4800])
        mock = patch("prepare.ARCHIVED_TEST_HASH", id_digest(self.test))
        mock.start()
        self.addCleanup(mock.stop)
        self.val = list(range(1000000, 1005000))

    def test_proxy_fixture_overlap(self):
        self.assertEqual(len(self.test & legacy_proxy()), 200)

    def test_disjoint_and_repeatable(self):
        a = split_ids(self.val, self.test)
        self.assertEqual(a, split_ids(self.val[::-1], self.test))
        self.assertEqual([len(v) for v in a.values()], [32, 200, 200, 500, 1000, 5000])
        self.assertEqual(len(set().union(*a.values())), 6932)

    def test_leakage(self):
        self.val[0] = min(self.test)
        with self.assertRaisesRegex(ValueError, "overlap"):
            split_ids(self.val, self.test)

    def test_wrong_test(self):
        self.test.pop()
        self.test.add(900000)
        with self.assertRaisesRegex(ValueError, "archived"):
            split_ids(self.val, self.test)

    def test_primary_frame(self):
        from prepare import read_image
        from PIL import Image
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "pair.jpg"
            Image.new("RGB", (20, 30), "red").save(
                path, format="MPO", save_all=True, append_images=[Image.new("RGB", (5, 5), "green")])
            self.assertEqual(read_image(path).size, (20, 30))

    def test_cache(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d)/"src.jpg", Path(d)/"dst.jpg"
            Image.new("RGB", (8, 8)).save(src)
            dst.write_bytes(b"truncated")
            fetch(dst, [src.as_uri()], image_check)
            self.assertEqual(fetch(dst, [], image_check), "cached")

    def test_references(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "val.json"
            rows = [{"id": i} for i in self.val]
            caps = [{"image_id": i, "caption": "fixture"} for i in self.val for _ in range(5)]
            p.write_text(json.dumps(dict(images=rows, annotations=caps)))
            self.assertEqual(len(parse(p)), 5000)
            p.write_text(json.dumps(dict(images=rows, annotations=caps[:-1])))
            with self.assertRaisesRegex(ValueError, "reference"):
                parse(p)


if __name__ == "__main__":
    unittest.main()
