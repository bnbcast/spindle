import unittest
from pathlib import Path

from spindle.extract import extract_sections, extract_specs

FIXTURES = Path(__file__).parent / "fixtures"


class ExtractSpecsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = (FIXTURES / "datasheet_a.txt").read_text(encoding="utf-8")
        cls.hits = extract_specs(cls.text, doc="doc", page=1)

    def _values(self, field: str) -> list[float]:
        return [hit["value"] for hit in self.hits if hit["field"] == field]

    def test_voltage(self):
        self.assertIn(24.0, self._values("voltage"))

    def test_power(self):
        self.assertIn(1500.0, self._values("power"))

    def test_speed_with_thousands_separator(self):
        self.assertIn(3000.0, self._values("speed"))

    def test_torque(self):
        self.assertIn(4.8, self._values("torque"))

    def test_temperature_range(self):
        ranges = [
            hit
            for hit in self.hits
            if hit["field"] == "temperature" and hit["value_high"] is not None
        ]
        self.assertTrue(any(hit["value"] == -10.0 and hit["value_high"] == 50.0 for hit in ranges))

    def test_pressure_converted_to_pascal(self):
        self.assertIn(1_000_000.0, self._values("pressure"))


class ExtractSectionsTest(unittest.TestCase):
    def test_sections_detected(self):
        text = (FIXTURES / "datasheet_a.txt").read_text(encoding="utf-8")
        cards = extract_sections([{"n": 1, "text": text}], doc="doc")
        sections = {card["section"] for card in cards}
        for expected in (
            "specifications",
            "wiring",
            "installation",
            "maintenance",
            "troubleshooting",
        ):
            self.assertIn(expected, sections)
        self.assertTrue(all(card["doc"] == "doc" for card in cards))


if __name__ == "__main__":
    unittest.main()
