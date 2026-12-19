"""Score a base model (optionally with a LoRA adapter) on the manufacturing eval.

Multiple-choice items are graded deterministically: the first A-D letter in the
generated text must match the answer key. Writes a JSON report and a Markdown
summary suitable for publishing.

    python scripts/eval_model.py --base HuggingFaceTB/SmolLM2-135M-Instruct \
        --out data/processed/eval/report-base.json
    python scripts/eval_model.py --base HuggingFaceTB/SmolLM2-135M-Instruct \
        --adapter data/models/manufacturing-lora --out data/processed/eval/report-lora.json
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT_TEMPLATE = "### Task\n{prompt}\n\n### Answer\n"
_LETTER = re.compile(r"\b([ABCD])\b")


def load_items(path: Path) -> list[dict]:
    items = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def predict_letter(text: str) -> str:
    match = _LETTER.search(text.strip())
    if match:
        return match.group(1)
    stripped = text.strip()
    return stripped[0] if stripped and stripped[0] in "ABCD" else ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--eval", type=Path, default=Path("data/processed/eval/manufacturing.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/eval/report.json"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    args = parser.parse_args()

    items = load_items(args.eval)
    if args.limit:
        items = items[: args.limit]
    if not items:
        raise SystemExit(f"no eval items in {args.eval} - run `python -m spindle make-eval` first")

    tokenizer = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForCausalLM.from_pretrained(args.base)
    label = "base"
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
        label = f"base+{args.adapter.name}"
    model.eval()

    results = []
    started = time.time()
    with torch.no_grad():
        for number, item in enumerate(items, start=1):
            prompt = PROMPT_TEMPLATE.format(prompt=item["prompt"])
            inputs = tokenizer(prompt, return_tensors="pt")
            output = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
            text = tokenizer.decode(
                output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
            )
            predicted = predict_letter(text)
            results.append(
                {
                    "id": item["id"],
                    "task": item["task"],
                    "answer": item["answer"],
                    "predicted": predicted,
                    "correct": predicted == item["answer"],
                    "output": text.strip()[:80],
                }
            )
            if number % 20 == 0:
                done = sum(r["correct"] for r in results)
                print(f"{number}/{len(items)}  acc {done / number:.3f}", flush=True)

    by_task: dict[str, dict] = {}
    for row in results:
        bucket = by_task.setdefault(row["task"], {"n": 0, "correct": 0})
        bucket["n"] += 1
        bucket["correct"] += int(row["correct"])
    for bucket in by_task.values():
        bucket["accuracy"] = round(bucket["correct"] / bucket["n"], 4)

    overall = {
        "model": label,
        "base": args.base,
        "adapter": str(args.adapter) if args.adapter else None,
        "items": len(results),
        "correct": sum(r["correct"] for r in results),
        "accuracy": round(sum(r["correct"] for r in results) / len(results), 4),
        "by_task": by_task,
        "seconds": round(time.time() - started, 1),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"overall": overall, "results": results}, indent=2), encoding="utf-8"
    )

    lines = [
        f"# Manufacturing eval - {label}",
        "",
        f"- base: `{args.base}`",
        f"- adapter: `{args.adapter}`" if args.adapter else "- adapter: none",
        f"- items: {overall['items']}",
        f"- accuracy: **{overall['accuracy']:.1%}** ({overall['correct']}/{overall['items']})",
        f"- seconds: {overall['seconds']}",
        "",
        "| task | n | correct | accuracy |",
        "| --- | ---: | ---: | ---: |",
    ]
    for task, bucket in sorted(by_task.items()):
        lines.append(
            f"| {task} | {bucket['n']} | {bucket['correct']} | {bucket['accuracy']:.1%} |"
        )
    print("\n".join(lines))
    print(f"\nreport -> {args.out}")


if __name__ == "__main__":
    main()
