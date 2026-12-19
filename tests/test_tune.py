import random
import unittest

from spindle import tune


class OptionsTest(unittest.TestCase):
    def test_needs_enough_distinct_options(self):
        rng = random.Random(0)
        self.assertIsNone(tune._options("a", ["a"], rng))
        self.assertEqual(sorted(tune._options("a", ["b", "c", "d"], rng)), ["a", "b", "c", "d"])

    def test_choice_item_records_the_letter(self):
        item = tune._choice_item("id1", "task", "stem", ["x", "y", "z", "w"], "z", {})
        self.assertEqual(item["answer"], "C")
        self.assertEqual(item["answer_text"], "z")
        self.assertIn("A) x", item["prompt"])

    def test_choice_prompt_lists_every_option(self):
        prompt = tune._choice_prompt("Question?", ["a", "b", "c", "d"])
        for line in ("A) a", "B) b", "C) c", "D) d"):
            self.assertIn(line, prompt)


if __name__ == "__main__":
    unittest.main()
