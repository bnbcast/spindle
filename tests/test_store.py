import tempfile
import unittest
from pathlib import Path

from spindle.store import Store


class StoreTest(unittest.TestCase):
    def test_content_addressed_put_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            sha, path, existed = store.put_bytes(
                b"hello", "text", origin="a.txt", license="internal", source="inbox"
            )
            self.assertFalse(existed)
            self.assertTrue(path.exists())

            sha2, path2, existed2 = store.put_bytes(
                b"hello", "text", origin="b.txt", license="internal", source="inbox"
            )
            self.assertEqual(sha, sha2)
            self.assertEqual(path, path2)
            self.assertTrue(existed2)
            self.assertEqual(len(store.ledger), 1)
            self.assertEqual(store.ledger[sha]["origin"], "a.txt")

    def test_ingest_inbox(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            (store.inbox_dir / "note.txt").write_text("drop zone", encoding="utf-8")
            stats = store.ingest_inbox()
            self.assertEqual(stats, {"collected": 1, "skipped": 0})
            stats = store.ingest_inbox()
            self.assertEqual(stats, {"collected": 0, "skipped": 1})


if __name__ == "__main__":
    unittest.main()
