"""Text normalization and quality filters."""

from __future__ import annotations

import re
import unicodedata

from .util import collapse_ws, dehyphenate, word_tokens

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_NL = re.compile(r"\n{3,}")


def normalize_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFKC", text)
    text = _CONTROL.sub(" ", text)
    text = dehyphenate(text)
    lines = [collapse_ws(line).rstrip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = _MULTI_NL.sub("\n\n", text)
    return text.strip()


def quality(text: str) -> dict:
    chars = len(text)
    lines = [line for line in text.splitlines() if line.strip()]
    return {
        "chars": chars,
        "words": len(word_tokens(text)),
        "ascii_ratio": round(sum(1 for c in text if c.isascii()) / chars, 4) if chars else 0.0,
        "digit_ratio": round(sum(1 for c in text if c.isdigit()) / chars, 4) if chars else 0.0,
        "unique_line_ratio": round(len(set(lines)) / len(lines), 4) if lines else 0.0,
    }


def quality_issues(
    text: str,
    *,
    min_chars: int = 500,
    min_ascii: float = 0.9,
    max_digit: float = 0.6,
    min_unique: float = 0.2,
) -> list[str]:
    q = quality(text)
    issues: list[str] = []
    if q["chars"] < min_chars:
        issues.append("too_short")
    if q["ascii_ratio"] < min_ascii:
        issues.append("non_ascii_heavy")
    if q["digit_ratio"] > max_digit:
        issues.append("numeric_heavy")
    if q["unique_line_ratio"] < min_unique:
        issues.append("boilerplate_heavy")
    return issues
