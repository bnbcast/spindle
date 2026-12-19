import unittest

from spindle.normalize import normalize_text, quality, quality_issues


class NormalizeTest(unittest.TestCase):
    def test_collapses_whitespace_and_control_chars(self):
        self.assertEqual(normalize_text("a\t\tb\x00c\r\n\r\n\r\nd"), "a b c\n\nd")

    def test_dehyphenates_line_breaks(self):
        self.assertEqual(normalize_text("connec-\ntion"), "connection")

    def test_quality_flags_short_text(self):
        self.assertIn("too_short", quality_issues("tiny", min_chars=100))

    def test_quality_metrics(self):
        q = quality("abc 123")
        self.assertEqual(q["chars"], 7)
        self.assertGreater(q["digit_ratio"], 0)
        self.assertEqual(q["ascii_ratio"], 1.0)


if __name__ == "__main__":
    unittest.main()
