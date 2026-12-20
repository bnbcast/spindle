"""Score a base model or LoRA adapter on the multiple-choice manufacturing eval.

    .venv\\Scripts\\python training/eval_model.py
    .venv\\Scripts\\python training/eval_model.py --adapter models/assistant-lora

Prints accuracy; with --out writes per-item predictions JSONL.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

LETTERS = ["A", "B", "C", "D"]


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def format_prompt(tokenizer, prompt: str) -> str:
    """Mirror the formatting used during training."""
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
    return prompt + "\nAnswer: "


def predict_letter(model, tokenizer, prompt: str, max_len: int = 256) -> str:
    inputs = tokenizer(
        format_prompt(tokenizer, prompt), return_tensors="pt", truncation=True, max_length=max_len
    )
    with torch.inference_mode():
        logits = model(**inputs).logits[0, -1]
    letter_ids = {}
    for letter in LETTERS:
        ids = set()
        for variant in (letter, " " + letter):
            tokens = tokenizer.encode(variant, add_special_tokens=False)
            if tokens:
                ids.add(tokens[-1])
        letter_ids[letter] = ids
    return max(
        LETTERS, key=lambda letter: max(logits[token_id].item() for token_id in letter_ids[letter])
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    parser.add_argument("--adapter", default="")
    parser.add_argument("--eval", default="data/processed/eval/manufacturing.jsonl")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.adapter or args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model)
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    items = read_jsonl(args.eval)
    if args.limit:
        items = items[: args.limit]
    if not items:
        raise SystemExit(f"no eval items in {args.eval} - run `spindle make-eval` first")

    rows = []
    correct = 0
    for item in items:
        letter = predict_letter(model, tokenizer, item["prompt"])
        ok = letter == item["answer"]
        correct += ok
        rows.append(
            {
                "id": item["id"],
                "task": item.get("task", ""),
                "prediction": letter,
                "answer": item["answer"],
                "correct": bool(ok),
            }
        )

    accuracy = correct / len(items)
    label = "fine-tuned" if args.adapter else "baseline"
    print(f"{label}: {correct}/{len(items)} correct ({accuracy:.1%})")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        print(f"predictions -> {out}")


if __name__ == "__main__":
    main()
