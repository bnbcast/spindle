import unittest
from pathlib import Path

from spindle.eval import (
    build_questions,
    evaluate,
    normalize_answer,
    questions_for_doc,
    questions_from_cards,
    questions_from_specs,
    score_answer,
    token_f1,
)

FIXTURES = Path(__file__).parent / "fixtures"


def _doc(sha: str = "a" * 64) -> dict:
    text = (FIXTURES / "datasheet_a.txt").read_text(encoding="utf-8")
    return {"sha256": sha, "title": "XR-200", "pages": [{"n": 1, "text": text}]}


class ScoringTest(unittest.TestCase):
    def test_normalize_answer(self):
        self.assertEqual(normalize_answer("Input Voltage: 24 VDC!"), "input voltage 24 vdc")

    def test_token_f1(self):
        self.assertEqual(token_f1("24 V", "24 V"), 1.0)
        self.assertEqual(token_f1("24 V", "24 A"), 0.5)
        self.assertEqual(token_f1("", "24 A"), 0.0)

    def test_numeric_equivalence_counts_as_exact(self):
        self.assertEqual(score_answer("1500 W", ["1.5 kW"])["exact"], 1.0)
        self.assertEqual(score_answer("24 V", ["24 VDC"])["exact"], 1.0)
        self.assertEqual(score_answer("12 A", ["6.5 A"])["exact"], 0.0)

    def test_contains_without_exact(self):
        scores = score_answer("the cause is overvoltage at the DC bus", ["overvoltage at the DC bus"])
        self.assertEqual(scores["contains"], 1.0)
        self.assertEqual(scores["exact"], 0.0)

    def test_evaluate_tallies(self):
        questions = [
            {
                "id": "q-0001",
                "type": "spec_lookup",
                "answers": ["24 V"],
                "evidence": {"page": 1},
            },
            {
                "id": "q-0002",
                "type": "spec_lookup",
                "answers": ["6.5 A"],
                "evidence": {"page": 2},
            },
        ]
        predictions = {
            "q-0001": {"prediction": "24 V", "cited_page": 1},
            "q-0002": {"prediction": "12 A", "cited_page": 3},
        }
        report = evaluate(questions, predictions)
        self.assertEqual(report["n"], 2)
        self.assertEqual(report["exact"], 0.5)
        self.assertEqual(report["citation"], 0.5)


class QuestionGenTest(unittest.TestCase):
    def test_questions_for_doc(self):
        questions = questions_for_doc(_doc())
        types = {q["type"] for q in questions}
        self.assertIn("spec_lookup", types)
        self.assertIn("spec_range", types)
        self.assertIn("error_code", types)
        for question in questions:
            self.assertTrue(question["answers"])
            self.assertIn("page", question["evidence"])
            self.assertFalse(question["reviewed"])

    def test_build_questions_caps_per_doc_and_assigns_ids(self):
        docs = [_doc("a" * 64), _doc("b" * 64)]
        questions = build_questions(docs, target=200, per_doc=2)
        self.assertLessEqual(len(questions), 4)
        self.assertEqual(
            [q["id"] for q in questions],
            [f"q-{i:04d}" for i in range(1, len(questions) + 1)],
        )

    def test_spec_cloze_masks_the_answer(self):
        specs = [
            {
                "doc": "a" * 64,
                "page": 1,
                "field": "voltage",
                "value": 24.0,
                "unit": "V",
                "raw": "24 VDC",
                "context": "Input voltage: 24 VDC and more text here",
            }
        ]
        questions = questions_from_specs(specs, {"a" * 64: "XR-200"})
        self.assertEqual(len(questions), 1)
        self.assertNotIn("24 VDC", questions[0]["question"])
        self.assertIn("____", questions[0]["question"])
        self.assertIn("24 VDC", questions[0]["answers"])

    def test_section_classification_from_cards(self):
        cards = [
            {
                "doc": "a" * 64,
                "section": "troubleshooting",
                "page_start": 2,
                "page_end": 2,
                "text": "x" * 250,
            }
        ]
        questions = questions_from_cards(cards, {"a" * 64: "XR-200"})
        self.assertEqual(len(questions), 1)
        self.assertEqual(questions[0]["answers"], ["troubleshooting"])


if __name__ == "__main__":
    unittest.main()
