"""Extract numeric specifications and section cards from parsed text.

Units are matched case-sensitively and normalized to SI-ish canonical units
(mA -> A, kW -> W, psi -> Pa, degF -> degC). Ambiguous word-like units
(`in`, `bar`, `lb`, `hp`) carry lower confidence. Bare `C`, `F`, `m`, and `g`
are intentionally not matched - they are too ambiguous in datasheet prose.
"""

from __future__ import annotations

import re

from . import config
from .records import card_record, spec_record
from .store import Store
from .util import JsonlWriter, collapse_ws, read_json_any, write_json

MAX_CARD_CHARS = 6000
MAX_CONTEXT = 80

# unit -> (field, factor to canonical unit, canonical unit, confidence)
UNIT_MAP: dict[str, tuple[str, float | None, str, float]] = {
    "VDC": ("voltage", 1.0, "V", 0.95),
    "VAC": ("voltage", 1.0, "V", 0.9),
    "Vrms": ("voltage", 1.0, "V", 0.9),
    "kV": ("voltage", 1e3, "V", 0.95),
    "mV": ("voltage", 1e-3, "V", 0.95),
    "V": ("voltage", 1.0, "V", 0.9),
    "mA": ("current", 1e-3, "A", 0.95),
    "uA": ("current", 1e-6, "A", 0.9),
    "µA": ("current", 1e-6, "A", 0.9),
    "A": ("current", 1.0, "A", 0.9),
    "kW": ("power", 1e3, "W", 0.95),
    "MW": ("power", 1e6, "W", 0.95),
    "mW": ("power", 1e-3, "W", 0.95),
    "hp": ("power", 745.7, "W", 0.6),
    "HP": ("power", 745.7, "W", 0.6),
    "W": ("power", 1.0, "W", 0.9),
    "kVA": ("apparent_power", 1e3, "VA", 0.95),
    "VA": ("apparent_power", 1.0, "VA", 0.9),
    "N·m": ("torque", 1.0, "N*m", 0.95),
    "Nm": ("torque", 1.0, "N*m", 0.9),
    "in-lb": ("torque", 0.112985, "N*m", 0.9),
    "ft-lb": ("torque", 1.35582, "N*m", 0.9),
    "RPM": ("speed", 1.0, "rpm", 0.95),
    "rpm": ("speed", 1.0, "rpm", 0.95),
    "kHz": ("frequency", 1e3, "Hz", 0.95),
    "MHz": ("frequency", 1e6, "Hz", 0.95),
    "Hz": ("frequency", 1.0, "Hz", 0.9),
    "°C": ("temperature", 1.0, "degC", 0.95),
    "°F": ("temperature", None, "degF", 0.9),
    "mbar": ("pressure", 100.0, "Pa", 0.9),
    "bar": ("pressure", 1e5, "Pa", 0.7),
    "psi": ("pressure", 6894.76, "Pa", 0.9),
    "MPa": ("pressure", 1e6, "Pa", 0.95),
    "kPa": ("pressure", 1e3, "Pa", 0.95),
    "Pa": ("pressure", 1.0, "Pa", 0.8),
    "mAh": ("charge", 3.6, "C", 0.95),
    "Ah": ("charge", 3600.0, "C", 0.9),
    "kWh": ("energy", 3.6e6, "J", 0.95),
    "Wh": ("energy", 3600.0, "J", 0.9),
    "kg": ("mass", 1.0, "kg", 0.95),
    "mg": ("mass", 1e-6, "kg", 0.9),
    "lb": ("mass", 0.453592, "kg", 0.7),
    "oz": ("mass", 0.0283495, "kg", 0.6),
    "mm": ("length", 1e-3, "m", 0.95),
    "cm": ("length", 1e-2, "m", 0.95),
    "in": ("length", 0.0254, "m", 0.6),
    "ft": ("length", 0.3048, "m", 0.6),
}

_SIGN = "+\u2212-"  # hyphen last: inside a class, "+-−" would be a range!
_NUM = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_NUM_SIGNED = rf"[{_SIGN}]?{_NUM}"
_UNIT_ALT = "|".join(re.escape(unit) for unit in sorted(UNIT_MAP, key=len, reverse=True))
_SPEC_RE = re.compile(
    rf"(?<![\w/])"
    rf"(?P<low>{_NUM_SIGNED})"
    rf"(?:\s*(?:to|through|\.\.\.?|[-–−~])\s*(?P<high>{_NUM_SIGNED}))?"
    rf"\s*(?P<unit>{_UNIT_ALT})(?![A-Za-z0-9])"
)

SECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("overview", re.compile(r"^(?:overview|description|introduction|general information)\b", re.I)),
    (
        "specifications",
        re.compile(
            r"^(?:specifications?|technical (?:data|specifications?)|electrical characteristics"
            r"|ratings?|performance)\b",
            re.I,
        ),
    ),
    ("wiring", re.compile(r"^(?:wiring|pinout|connections?|terminals?|interface)\b", re.I)),
    ("installation", re.compile(r"^(?:installation|mounting|assembly|commissioning)\b", re.I)),
    ("operation", re.compile(r"^(?:operation|operating instructions|usage|setup)\b", re.I)),
    ("maintenance", re.compile(r"^(?:maintenance|service|inspection|lubrication)\b", re.I)),
    (
        "troubleshooting",
        re.compile(r"^(?:troubleshooting|faults?|diagnostics?|alarms?|error codes?)\b", re.I),
    ),
    ("safety", re.compile(r"^(?:safety|warnings?|cautions?|hazards?)\b", re.I)),
    ("ordering", re.compile(r"^(?:ordering|order information|part numbers?|accessories)\b", re.I)),
]

_HEADING_MAX = 80


def _to_float(raw: str) -> float:
    return float(raw.replace(",", "").replace("−", "-"))


def _canonical(unit: str, value: float) -> tuple[float, str]:
    _, factor, canonical, _ = UNIT_MAP[unit]
    if factor is None:  # degF
        return (value - 32.0) * 5.0 / 9.0, "degC"
    return value * factor, canonical


def extract_specs(text: str, *, doc: str = "", page: int = 1) -> list[dict]:
    hits = []
    for match in _SPEC_RE.finditer(text):
        unit = match.group("unit")
        low = _to_float(match.group("low"))
        high_raw = match.group("high")
        high = _to_float(high_raw) if high_raw else None

        value, canonical = _canonical(unit, low)
        value_high = _canonical(unit, high)[0] if high is not None else None
        if value_high is not None and value_high < value:
            value, value_high = value_high, value

        context = collapse_ws(text[max(0, match.start() - MAX_CONTEXT) : match.end() + MAX_CONTEXT])
        hits.append(
            spec_record(
                doc=doc,
                page=page,
                field=UNIT_MAP[unit][0],
                value=round(value, 6),
                value_high=round(value_high, 6) if value_high is not None else None,
                unit=canonical,
                raw=collapse_ws(match.group(0)),
                context=context,
                confidence=UNIT_MAP[unit][3],
            )
        )
    return hits


def _heading_section(line: str) -> str | None:
    stripped = line.strip().strip(":").strip()
    if not stripped or len(stripped) > _HEADING_MAX:
        return None
    if stripped.endswith((".", ";", ",")) or len(stripped.split()) > 8:
        return None  # prose such as "Error code E-204 indicates ..." is content, not a heading
    for section, pattern in SECTION_PATTERNS:
        if pattern.match(stripped):
            return section
    return None


def extract_sections(pages: list[dict], *, doc: str = "") -> list[dict]:
    cards: list[dict] = []
    state = {"section": "front_matter", "pages": [], "buffer": []}

    def flush():
        text = "\n".join(state["buffer"]).strip()
        if not text:
            return
        page_start, page_end = min(state["pages"]), max(state["pages"])
        for offset in range(0, len(text), MAX_CARD_CHARS):
            cards.append(
                card_record(
                    doc=doc,
                    section=state["section"],
                    page_start=page_start,
                    page_end=page_end,
                    text=text[offset : offset + MAX_CARD_CHARS],
                )
            )
        state["buffer"] = []
        state["pages"] = []

    for page in pages:
        number = page.get("n", 0)
        for line in page.get("text", "").splitlines():
            section = _heading_section(line)
            if section:
                flush()
                state["section"] = section
                continue
            state["buffer"].append(line)
            state["pages"].append(number)
    flush()
    return cards


def extract_all(*, limit: int | None = None, store: Store | None = None) -> dict:
    store = store or Store()
    stats = {"docs": 0, "specs": 0, "cards": 0, "failed": 0}
    fields: dict[str, int] = {}
    sections: dict[str, int] = {}

    ledger = sorted(store.ledger.items())
    if limit is not None:
        ledger = ledger[:limit]

    with (
        JsonlWriter(config.PROCESSED / "specs.jsonl") as specs_out,
        JsonlWriter(config.PROCESSED / "cards.jsonl") as cards_out,
    ):
        for sha, _entry in ledger:
            parsed = read_json_any(config.parsed_path(sha))
            if not parsed:
                continue
            try:
                pages = parsed.get("pages", [])
                for page in pages:
                    for hit in extract_specs(page.get("text", ""), doc=sha, page=page.get("n", 0)):
                        specs_out.write(hit)
                        stats["specs"] += 1
                        fields[hit["field"]] = fields.get(hit["field"], 0) + 1
                for card in extract_sections(pages, doc=sha):
                    cards_out.write(card)
                    stats["cards"] += 1
                    sections[card["section"]] = sections.get(card["section"], 0) + 1
                stats["docs"] += 1
            except Exception as exc:  # keep the batch moving
                stats["failed"] += 1
                print(f"[fail] {sha[:12]}: {exc}")

    summary = {**stats, "fields": fields, "sections": sections}
    write_json(config.PROCESSED / "extract-stats.json", summary)
    print(f"extract: {stats['docs']} docs, {stats['specs']} specs, {stats['cards']} cards")
    return summary
