import unittest

from spindle.spdl import FORMAT_NAME, parse_document, render_document


def _parsed() -> dict:
    return {
        "sha256": "a" * 64,
        "title": "Demo",
        "source": "fixtures",
        "license": "internal",
        "kind": "text",
        "pages": [{"n": 1, "text": "hello"}],
        "text": "hello",
    }


class SpdlTest(unittest.TestCase):
    def test_round_trip(self):
        rendered = render_document(
            _parsed(),
            [
                {"section": "specifications", "page_start": 1, "page_end": 2, "text": "24 VDC"},
                {"section": "wiring", "page_start": 2, "page_end": 2, "text": "Line one\nline two"},
            ],
        )
        doc = parse_document(rendered)
        self.assertEqual(doc["format"], FORMAT_NAME)
        self.assertEqual(doc["meta"]["title"], "Demo")
        self.assertEqual([s["section"] for s in doc["sections"]], ["specifications", "wiring"])
        self.assertEqual(doc["sections"][0]["text"], "24 VDC")
        self.assertEqual(doc["sections"][1]["text"], "Line one\nline two")

    def test_escapes_structural_lines_losslessly(self):
        tricky = "$$ section=fake pages=9-9\n@id not-meta\n#!end\n\\backslash"
        rendered = render_document(
            _parsed(), [{"section": "body", "page_start": 1, "page_end": 1, "text": tricky}]
        )
        doc = parse_document(rendered)
        self.assertEqual(len(doc["sections"]), 1)
        self.assertEqual(doc["sections"][0]["text"], tricky)

    def test_defaults_to_body_section(self):
        doc = parse_document(render_document(_parsed()))
        self.assertEqual([s["section"] for s in doc["sections"]], ["body"])
        self.assertEqual(doc["sections"][0]["text"], "hello")

    def test_rejects_missing_header(self):
        with self.assertRaises(ValueError):
            parse_document("hello")

    def test_rejects_missing_end(self):
        with self.assertRaises(ValueError):
            parse_document("#!spindle v1\n@id x\n")


if __name__ == "__main__":
    unittest.main()
