"""Eval set generation and scoring.

Questions (data/evals/questions.jsonl):
    {"id", "doc", "type", "question", "answers", "evidence": {"page", "quote"},
     "reviewed"}

Predictions:
    {"id", "prediction", "cited_page"}

See docs/EVAL.md for the full protocol.
"""

from __future__ import annotations

import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

from . import config
from .extract import extract_specs
from .store import Store
from .util import read_json_any, read_jsonl, write_jsonl

SPEC_LINE_RE = re.compile(
    r"^(?P<label>[A-Z][A-Za-z0-9 /().\-]{2,60}):\s*(?P<value>.+)$", re.MULTILINE
)
ERROR_CODE_RE = re.compile(
    r"(?i)\berror(?:\s+code)?\s+(?P<code>[A-Z]-?\d{2,5})\b"
    r"\s*(?:indicates|means|is|occurs when)\s*(?P<meaning>[^.\n]+)"
)

QUESTION_TYPES = (
    "spec_lookup",
    "spec_range",
    "error_code",
    "spec_cloze",
    "section_classification",
)


# --------------------------------------------------------------------------- #
# Question generation
# --------------------------------------------------------------------------- #


def questions_for_doc(doc: dict, max_questions: int = 50) -> list[dict]:
    """doc: {"sha256", "title", "pages": [{"n", "text"}]} -> question candidates."""
    sha = doc.get("sha256", "")
    title = (doc.get("title") or sha[:8]).strip()
    candidates: list[dict] = []

    for page in doc.get("pages", []):
        number = page.get("n", 0)
        text = page.get("text", "")

        for match in SPEC_LINE_RE.finditer(text):
            label = match.group("label").strip()
            value = match.group("value").strip()
            if len(value) > 80 or not any(char.isdigit() for char in value):
                continue
            hits = extract_specs(value)
            if not hits:
                continue
            answers = [value]
            canonical = f"{hits[0]['value']:g} {hits[0]['unit']}"
            if canonical not in answers:
                answers.append(canonical)
            candidates.append(
                {
                    "doc": sha,
                    "type": "spec_lookup",
                    "question": f"What is the {label.lower()} specified in '{title}'?",
                    "answers": answers,
                    "evidence": {"page": number, "quote": match.group(0).strip()},
                    "reviewed": False,
                }
            )

        for hit in extract_specs(text):
            if hit["value_high"] is None:
                continue
            candidates.append(
                {
                    "doc": sha,
                    "type": "spec_range",
                    "question": f"What is the {hit['field']} range given in '{title}'?",
                    "answers": [hit["raw"]],
                    "evidence": {"page": number, "quote": hit["context"]},
                    "reviewed": False,
                }
            )

        for match in ERROR_CODE_RE.finditer(text):
            code = match.group("code").upper()
            meaning = match.group("meaning").strip()
            candidates.append(
                {
                    "doc": sha,
                    "type": "error_code",
                    "question": f"What does error code {code} indicate?",
                    "answers": [meaning],
                    "evidence": {"page": number, "quote": match.group(0).strip()},
                    "reviewed": False,
                }
            )

    return candidates[:max_questions]


def questions_from_specs(specs: list[dict], titles: dict[str, str]) -> list[dict]:
    """Cloze questions from extracted specs: the value is masked out of the context."""
    questions = []
    for row in specs:
        context = (row.get("context") or "").strip()
        raw = (row.get("raw") or "").strip()
        if not raw or raw not in context or len(context) < 30:
            continue
        masked = context.replace(raw, "____", 1)
        title = titles.get(row["doc"], row["doc"][:8])
        field = row["field"].replace("_", " ")
        answers = [raw]
        canonical = f"{row['value']:g} {row['unit']}"
        if canonical not in answers:
            answers.append(canonical)
        questions.append(
            {
                "doc": row["doc"],
                "type": "spec_cloze",
                "question": f"In '{title}', fill in the blank ({field}): \"{masked[:200]}\"",
                "answers": answers,
                "evidence": {"page": row.get("page", 0), "quote": context},
                "reviewed": False,
            }
        )
    return questions


def questions_from_cards(
    cards: list[dict], titles: dict[str, str], min_chars: int = 200
) -> list[dict]:
    """Section classification from section cards (no heading leakage in the snippet)."""
    questions = []
    for row in cards:
        text = (row.get("text") or "").strip()
        section = row.get("section")
        if not section or section == "front_matter" or len(text) < min_chars:
            continue
        snippet = text[:240].strip()
        title = titles.get(row["doc"], row["doc"][:8])
        questions.append(
            {
                "doc": row["doc"],
                "type": "section_classification",
                "question": f"Which section of '{title}' is this excerpt from?\n\n{snippet}",
                "answers": [section],
                "evidence": {"page": row.get("page_start", 0), "quote": snippet[:80]},
                "reviewed": False,
            }
        )
    return questions


def build_questions(
    docs: list[dict],
    *,
    target: int = 200,
    per_doc: int = 5,
    extra_candidates: list[dict] | None = None,
) -> list[dict]:
    """Generate, dedupe, deterministically shuffle, cap per doc, and id."""
    candidates: list[dict] = []
    for doc in docs:
        candidates.extend(questions_for_doc(doc, max_questions=per_doc * 3))
    if extra_candidates:
        candidates.extend(extra_candidates)

    seen: set[tuple[str, str]] = set()
    unique: list[dict] = []
    for question in candidates:
        key = (question["doc"], question["question"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(question)

    unique.sort(key=lambda q: (q["doc"], q["question"]))
    random.Random(0).shuffle(unique)

    counts: Counter[str] = Counter()
    selected: list[dict] = []
    for question in unique:
        if counts[question["doc"]] >= per_doc:
            continue
        counts[question["doc"]] += 1
        selected.append(question)
        if len(selected) >= target:
            break

    for index, question in enumerate(selected, start=1):
        question["id"] = f"q-{index:04d}"
    return selected


def generate_questions(
    *, target: int = 200, per_doc: int = 5, out: str | Path | None = None, store: Store | None = None
) -> dict:
    store = store or Store()
    docs = []
    titles: dict[str, str] = {}
    for row in read_jsonl(config.PROCESSED / "corpus.jsonl"):
        parsed = read_json_any(config.parsed_path(row["sha256"]))
        if not parsed:
            continue
        titles[row["sha256"]] = row.get("title") or ""
        docs.append(
            {
                "sha256": row["sha256"],
                "title": row.get("title") or "",
                "pages": parsed.get("pages", []),
            }
        )
    extra = questions_from_specs(list(read_jsonl(config.PROCESSED / "specs.jsonl")), titles)
    extra += questions_from_cards(list(read_jsonl(config.PROCESSED / "cards.jsonl")), titles)
    questions = build_questions(
        docs, target=target, per_doc=per_doc, extra_candidates=extra
    )
    out_path = Path(out) if out else config.EVALS / "questions.jsonl"
    write_jsonl(out_path, questions)
    print(f"eval-gen: {len(questions)} questions from {len(docs)} docs -> {out_path}")
    return {"questions": len(questions), "docs": len(docs), "out": str(out_path)}


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #


def normalize_answer(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").lower()
    text = re.sub(r"[^a-z0-9.]+", " ", text)
    return re.sub(r"\s+", " ", text).strip(" .")


def token_f1(prediction: str, gold: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    overlap = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def _numeric_equivalent(a: str, b: str) -> bool:
    hits_a = extract_specs(a)
    hits_b = extract_specs(b)
    for hit_a in hits_a:
        for hit_b in hits_b:
            if hit_a["field"] != hit_b["field"]:
                continue
            tolerance = max(1e-6, abs(hit_b["value"]) * 0.01)
            if abs(hit_a["value"] - hit_b["value"]) <= tolerance:
                return True
    return False


def score_answer(prediction: str, golds: list[str]) -> dict:
    norm_pred = normalize_answer(prediction)
    best = {"exact": 0.0, "contains": 0.0, "f1": 0.0}
    for gold in golds:
        norm_gold = normalize_answer(gold)
        exact = 1.0 if norm_pred == norm_gold else 0.0
        if not exact and _numeric_equivalent(prediction, gold):
            exact = 1.0
        contains = (
            1.0 if norm_gold and (norm_gold in norm_pred or norm_pred in norm_gold) else 0.0
        )
        best["exact"] = max(best["exact"], exact)
        best["contains"] = max(best["contains"], contains)
        best["f1"] = max(best["f1"], token_f1(prediction, gold))
    return best


def evaluate(questions: list[dict], predictions: dict[str, dict]) -> dict:
    by_type: dict[str, dict] = {}
    totals = {"n": 0, "exact": 0.0, "contains": 0.0, "f1": 0.0, "citation": 0.0}
    for question in questions:
        prediction = predictions.get(question["id"], {})
        text = prediction.get("prediction", "")
        scores = score_answer(text, question["answers"])
        scores["citation"] = (
            1.0 if prediction.get("cited_page") == question["evidence"]["page"] else 0.0
        )

        bucket = by_type.setdefault(
            question["type"], {"n": 0, "exact": 0.0, "contains": 0.0, "f1": 0.0, "citation": 0.0}
        )
        for key in ("exact", "contains", "f1", "citation"):
            bucket[key] += scores[key]
            totals[key] += scores[key]
        bucket["n"] += 1
        totals["n"] += 1

    def averages(row: dict) -> dict:
        n = row["n"] or 1
        return {
            "n": row["n"],
            "exact": round(row["exact"] / n, 3),
            "contains": round(row["contains"] / n, 3),
            "f1": round(row["f1"] / n, 3),
            "citation": round(row["citation"] / n, 3),
        }

    return {**averages(totals), "by_type": {name: averages(row) for name, row in by_type.items()}}


def load_predictions(path: str | Path) -> dict[str, dict]:
    return {row["id"]: row for row in read_jsonl(path)}


def score_predictions(
    *, questions_path: str | Path, predictions_path: str | Path, as_json: bool = False
) -> dict:
    questions = list(read_jsonl(questions_path))
    report = evaluate(questions, load_predictions(predictions_path))
    if as_json:
        import json

        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"questions   {report['n']}")
        print(f"exact       {report['exact']}")
        print(f"contains    {report['contains']}")
        print(f"f1          {report['f1']}")
        print(f"citation    {report['citation']}")
        for name, row in report["by_type"].items():
            print(f"  {name:<14} n={row['n']:<4} exact={row['exact']}")
    return report
