"""Prepare the manufacturing eval and SFT data from processed artifacts.

Both are derived from the corpus, never from raw scraping:

- eval items come from held-out splits (val/test) only, and are
  multiple-choice so grading is deterministic - no judge model needed.
- SFT pairs come from the train split only, so eval documents never leak
  into training.

Join key is the document sha256: corpus.jsonl carries the split, specs.jsonl
and cards.jsonl carry the extracted content.
"""

from __future__ import annotations

import random
from pathlib import Path

from . import config
from .util import read_jsonl, sha256_text, write_json, write_jsonl

SEED = 13
MIN_SPEC_CONFIDENCE = 0.9
MAX_CONTEXT = 320
MAX_OPTION = 40

SECTION_CHOICES = [
    "overview",
    "specifications",
    "wiring",
    "installation",
    "operation",
    "maintenance",
    "troubleshooting",
    "safety",
    "ordering",
]


def _corpus_splits() -> dict[str, str]:
    return {row["sha256"]: row.get("split", "") for row in read_jsonl(config.PROCESSED / "corpus.jsonl")}


def _options(correct: str, pool: list[str], rng: random.Random, count: int = 4) -> list[str] | None:
    seen = {correct}
    picks = [correct]
    for candidate in pool:
        if len(picks) >= count:
            break
        if candidate in seen:
            continue
        seen.add(candidate)
        picks.append(candidate)
    if len(picks) < count:
        return None
    rng.shuffle(picks)
    return picks


def _choice_prompt(stem: str, options: list[str]) -> str:
    letters = "ABCD"
    body = "\n".join(f"{letters[i]}) {option}" for i, option in enumerate(options))
    return f"{stem}\n{body}\nAnswer with the letter only."


def _choice_item(item_id: str, task: str, prompt: str, options: list[str], answer: str, meta: dict) -> dict:
    letters = "ABCD"
    return {
        "id": item_id,
        "task": task,
        "prompt": prompt,
        "answer": letters[options.index(answer)],
        "answer_text": answer,
        "options": options,
        **meta,
    }


def build_eval(
    *,
    per_task: int = 40,
    seed: int = SEED,
    split_names: tuple[str, ...] = ("val", "test"),
    out_dir=None,
) -> dict:
    """Write data/processed/eval/manufacturing.jsonl from held-out documents."""
    rng = random.Random(seed)
    splits = _corpus_splits()
    held_out = {sha for sha, split in splits.items() if split in split_names}

    specs = [row for row in read_jsonl(config.PROCESSED / "specs.jsonl") if row.get("doc") in held_out]
    cards = [row for row in read_jsonl(config.PROCESSED / "cards.jsonl") if row.get("doc") in held_out]

    by_field: dict[str, list[str]] = {}
    for row in specs:
        if row.get("confidence", 0) >= MIN_SPEC_CONFIDENCE:
            by_field.setdefault(row["field"], []).append(row["raw"])

    items: list[dict] = []
    seen_prompts: set[str] = set()

    # Task 1: spec extraction (multiple choice over the same field).
    candidates = [
        row
        for row in specs
        if row.get("confidence", 0) >= MIN_SPEC_CONFIDENCE
        and 30 <= len(row.get("context", "")) <= MAX_CONTEXT
        and 0 < len(row.get("raw", "")) <= MAX_OPTION
        and row.get("value")
    ]
    rng.shuffle(candidates)
    for row in candidates:
        if sum(1 for item in items if item["task"] == "spec_extraction") >= per_task:
            break
        pool = [raw for raw in by_field.get(row["field"], []) if raw != row["raw"]]
        options = _options(row["raw"], pool, rng)
        if not options:
            continue
        field = row["field"].replace("_", " ")
        prompt = _choice_prompt(
            f"Datasheet excerpt:\n{row['context']}\n\nWhat is the {field} rating?", options
        )
        key = sha256_text(prompt)
        if key in seen_prompts:
            continue
        seen_prompts.add(key)
        items.append(
            _choice_item(
                f"spec-{key[:10]}",
                "spec_extraction",
                prompt,
                options,
                row["raw"],
                {"doc": row["doc"], "page": row.get("page", 0)},
            )
        )

    # Task 2: section classification over section cards.
    card_candidates = [
        row
        for row in cards
        if row.get("section") in SECTION_CHOICES and len(row.get("text", "")) >= 120
    ]
    rng.shuffle(card_candidates)
    for row in card_candidates:
        if sum(1 for item in items if item["task"] == "section_classification") >= per_task:
            break
        options = _options(row["section"], SECTION_CHOICES, rng)
        if not options:
            continue
        snippet = row["text"][:MAX_CONTEXT].strip()
        prompt = _choice_prompt(
            f"Technical manual excerpt:\n{snippet}\n\nWhich section is this excerpt from?", options
        )
        key = sha256_text(prompt)
        if key in seen_prompts:
            continue
        seen_prompts.add(key)
        items.append(
            _choice_item(
                f"section-{key[:10]}",
                "section_classification",
                prompt,
                options,
                row["section"],
                {"doc": row["doc"], "page": row.get("page_start", 0)},
            )
        )

    out_dir = out_dir or (config.PROCESSED / "eval")
    write_jsonl(out_dir / "manufacturing.jsonl", items)
    by_task: dict[str, int] = {}
    for item in items:
        by_task[item["task"]] = by_task.get(item["task"], 0) + 1
    stats = {
        "items": len(items),
        "by_task": by_task,
        "held_out_docs": len(held_out),
        "specs_considered": len(specs),
        "cards_considered": len(cards),
        "seed": seed,
        "per_task": per_task,
    }
    write_json(out_dir / "manifest.json", stats)
    print(f"eval: {len(items)} items {by_task} from {len(held_out)} held-out docs")
    return stats


def build_sft(*, max_pairs: int = 4000, seed: int = SEED) -> dict:
    """Write data/processed/sft/train.jsonl from train-split documents."""
    rng = random.Random(seed)
    splits = _corpus_splits()
    train_docs = {sha for sha, split in splits.items() if split == "train"}

    specs = [row for row in read_jsonl(config.PROCESSED / "specs.jsonl") if row.get("doc") in train_docs]
    cards = [row for row in read_jsonl(config.PROCESSED / "cards.jsonl") if row.get("doc") in train_docs]

    pairs: list[dict] = []
    for row in specs:
        if row.get("confidence", 0) < MIN_SPEC_CONFIDENCE:
            continue
        if not (30 <= len(row.get("context", "")) <= MAX_CONTEXT) or not row.get("raw"):
            continue
        field = row["field"].replace("_", " ")
        pairs.append(
            {
                "task": "spec_extraction",
                "prompt": f"Datasheet excerpt:\n{row['context']}\n\nWhat is the {field} rating?",
                "response": row["raw"],
            }
        )
    for row in cards:
        if row.get("section") not in SECTION_CHOICES or len(row.get("text", "")) < 120:
            continue
        pairs.append(
            {
                "task": "section_classification",
                "prompt": (
                    f"Technical manual excerpt:\n{row['text'][:MAX_CONTEXT].strip()}\n\n"
                    "Which section is this excerpt from? Answer with one of: "
                    + ", ".join(SECTION_CHOICES)
                    + "."
                ),
                "response": row["section"],
            }
        )

    rng.shuffle(pairs)
    pairs = pairs[:max_pairs]
    out_dir = config.PROCESSED / "sft"
    write_jsonl(out_dir / "train.jsonl", pairs)
    by_task: dict[str, int] = {}
    for pair in pairs:
        by_task[pair["task"]] = by_task.get(pair["task"], 0) + 1
    stats = {"pairs": len(pairs), "by_task": by_task, "train_docs": len(train_docs)}
    write_json(out_dir / "stats.json", stats)
    print(f"sft: {len(pairs)} pairs {by_task} from {len(train_docs)} train docs")
    return stats


def build_sft_mc(*, per_task: int = 100, seed: int = SEED) -> dict:
    """SFT pairs in exactly the multiple-choice format used by the eval."""
    source_dir = config.PROCESSED / "sft-mc-source"
    build_eval(per_task=per_task, seed=seed, split_names=("train",), out_dir=source_dir)
    items = list(read_jsonl(source_dir / "manufacturing.jsonl"))
    pairs = [
        {"task": item["task"], "prompt": item["prompt"], "response": item["answer"]}
        for item in items
    ]
    out_dir = config.PROCESSED / "sft"
    write_jsonl(out_dir / "train_mc.jsonl", pairs)
    by_task: dict[str, int] = {}
    for pair in pairs:
        by_task[pair["task"]] = by_task.get(pair["task"], 0) + 1
    stats = {"pairs": len(pairs), "by_task": by_task}
    write_json(out_dir / "mc_stats.json", stats)
    print(f"sft-mc: {len(pairs)} pairs {by_task}")
    return stats
