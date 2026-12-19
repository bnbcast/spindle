import unittest
from pathlib import Path

from spindle.dedupe import cluster_docs, plan_duplicates

FIXTURES = Path(__file__).parent / "fixtures"
SHA_A = "a" * 64
SHA_A2 = "b" * 64
SHA_B = "c" * 64


def _doc(name: str, sha: str) -> dict:
    return {"sha256": sha, "text": (FIXTURES / name).read_text(encoding="utf-8")}


class DedupeTest(unittest.TestCase):
    def setUp(self):
        self.docs = [
            _doc("datasheet_a.txt", SHA_A),
            _doc("datasheet_a2.txt", SHA_A2),
            _doc("datasheet_b.txt", SHA_B),
        ]

    def test_near_duplicates_cluster_together(self):
        clusters = cluster_docs(self.docs)
        self.assertEqual(clusters[SHA_A], clusters[SHA_A2])
        self.assertNotEqual(clusters[SHA_A], clusters[SHA_B])

    def test_plan_keeps_one_per_cluster(self):
        plan = {row["sha256"]: row for row in plan_duplicates(self.docs)}
        kept = [row for row in plan.values() if row["keep"]]
        self.assertEqual(len(kept), 2)
        self.assertEqual(plan[SHA_A]["cluster"], plan[SHA_A2]["cluster"])
        self.assertNotEqual(plan[SHA_A]["cluster"], plan[SHA_B]["cluster"])


if __name__ == "__main__":
    unittest.main()
