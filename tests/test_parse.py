import unittest

from spindle.parse import ParseError, parse_bytes


class ParseTest(unittest.TestCase):
    def test_text_document(self):
        record = parse_bytes(b"Hello\n\nWorld", "text")
        self.assertEqual(record["parser"], "text")
        self.assertEqual(len(record["pages"]), 1)
        self.assertIn("Hello", record["text"])

    def test_html_document_strips_scripts(self):
        html = b"<html><body><p>Hello</p><script>bad()</script><p>World</p></body></html>"
        record = parse_bytes(html, "html")
        self.assertIn("Hello", record["text"])
        self.assertIn("World", record["text"])
        self.assertNotIn("bad()", record["text"])

    def test_unsupported_kind(self):
        with self.assertRaises(ParseError):
            parse_bytes(b"x", "bin")


if __name__ == "__main__":
    unittest.main()
