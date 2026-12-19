import unittest
from unittest import mock

from spindle import sources


class DiscoverTest(unittest.TestCase):
    def test_dedupes_by_origin_across_queries(self):
        entry = {
            "origin": "https://example.gov/manual.pdf",
            "license": "public-domain",
            "source": "ntrs",
            "title": "manual",
            "kind": "pdf",
            "tags": [],
            "notes": "",
        }
        other = {**entry, "origin": "https://example.gov/other.pdf"}
        with mock.patch.object(
            sources, "discover_ntrs", side_effect=lambda q, n: iter([entry, other])
        ):
            rows = sources.discover("ntrs", ["servo", "pump"], 5)
        self.assertEqual(
            [row["origin"] for row in rows],
            ["https://example.gov/manual.pdf", "https://example.gov/other.pdf"],
        )

    def test_unknown_source_raises(self):
        with self.assertRaises(ValueError):
            sources.discover("nope", ["q"], 1)


if __name__ == "__main__":
    unittest.main()
