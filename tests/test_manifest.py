import json
import tempfile
import unittest
from pathlib import Path

from spindle.manifest import ManifestError, load_manifest


def _write(tmp: Path, rows) -> Path:
    path = tmp / "manifest.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


class ManifestTest(unittest.TestCase):
    def test_loads_valid_entries_and_dedupes_origins(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp),
                [
                    {
                        "origin": "https://example.gov/a.pdf",
                        "license": "public-domain",
                        "source": "nist",
                    },
                    {"origin": "https://example.gov/a.pdf", "license": "cc0", "source": "dup"},
                    {
                        "origin": "data/b.txt",
                        "license": "Internal",
                        "source": "inbox",
                        "tags": ["x"],
                    },
                ],
            )
            entries = load_manifest(path)
            self.assertEqual(len(entries), 2)
            self.assertEqual(entries[0]["license"], "public-domain")
            self.assertEqual(entries[1]["license"], "internal")
            self.assertEqual(entries[1]["tags"], ("x",))

    def test_rejects_missing_license(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp), [{"origin": "x", "source": "y"}])
            with self.assertRaises(ManifestError):
                load_manifest(path)

    def test_rejects_disallowed_license(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp), [{"origin": "x", "license": "all-rights-reserved", "source": "y"}]
            )
            with self.assertRaises(ManifestError):
                load_manifest(path)

    def test_rejects_invalid_kind(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp), [{"origin": "x", "license": "cc0", "source": "y", "kind": "exe"}]
            )
            with self.assertRaises(ManifestError):
                load_manifest(path)


if __name__ == "__main__":
    unittest.main()
