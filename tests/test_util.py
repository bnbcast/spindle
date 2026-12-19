import tempfile
import unittest
from pathlib import Path

from spindle.util import (
    dehyphenate,
    estimate_tokens,
    read_json_any,
    read_jsonl,
    sha256_text,
    stable_hash,
    word_shingles,
    write_json_gz,
    write_jsonl,
)


class UtilTest(unittest.TestCase):
    def test_dehyphenate(self):
        self.assertEqual(dehyphenate("connec-\ntion"), "connection")

    def test_sha256_text_is_stable(self):
        self.assertEqual(sha256_text("abc"), sha256_text("abc"))
        self.assertNotEqual(sha256_text("abc"), sha256_text("abd"))

    def test_stable_hash_is_deterministic(self):
        self.assertEqual(stable_hash("shingle"), stable_hash("shingle"))
        self.assertNotEqual(stable_hash("shingle"), stable_hash("shingle", seed=1))

    def test_word_shingles(self):
        shingles = word_shingles("the quick brown fox jumps over the lazy dog", k=3)
        self.assertIn("the quick brown", shingles)
        self.assertEqual(len(shingles), 7)

    def test_estimate_tokens(self):
        self.assertEqual(estimate_tokens("a" * 400), 100)
        self.assertEqual(estimate_tokens(""), 1)

    def test_jsonl_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            write_jsonl(path, [{"a": 1}, {"b": 2}])
            self.assertEqual(list(read_jsonl(path)), [{"a": 1}, {"b": 2}])

    def test_json_gz_roundtrip_is_smaller(self):
        import json

        with tempfile.TemporaryDirectory() as tmp:
            gz_path = Path(tmp) / "doc.json.gz"
            payload = {"text": "servo drive " * 200, "pages": [{"n": 1, "text": "x" * 500}]}
            write_json_gz(gz_path, payload)
            self.assertEqual(read_json_any(gz_path), payload)
            plain = json.dumps(payload).encode("utf-8")
            self.assertLess(gz_path.stat().st_size, len(plain))


if __name__ == "__main__":
    unittest.main()
