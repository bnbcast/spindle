"""LoRA fine-tune a small causal LM on Spindle SFT pairs.

CPU-friendly: tiny base model, short sequences, loss only on the answer tokens.

    python scripts/train_lora.py --base HuggingFaceTB/SmolLM2-135M-Instruct \
        --data data/processed/sft/train.jsonl --out data/models/smollm2-manufacturing-lora \
        --max-steps 300
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT_TEMPLATE = "### Task\n{prompt}\n\n### Answer\n"


def load_pairs(path: Path) -> list[dict]:
    pairs = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                pairs.append(json.loads(line))
    return pairs


def encode_pair(tokenizer, pair: dict, max_len: int) -> tuple[list[int], list[int]] | None:
    prompt = PROMPT_TEMPLATE.format(prompt=pair["prompt"])
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(pair["response"] + tokenizer.eos_token, add_special_tokens=False)[
        "input_ids"
    ]
    input_ids = (prompt_ids + answer_ids)[:max_len]
    labels = ([-100] * len(prompt_ids) + answer_ids)[:max_len]
    if not any(label != -100 for label in labels):
        return None
    return input_ids, labels


def collate(batch: list[tuple[list[int], list[int]]], pad_id: int) -> dict:
    width = max(len(ids) for ids, _ in batch)
    input_ids, labels, attention = [], [], []
    for ids, lbl in batch:
        pad = width - len(ids)
        input_ids.append(ids + [pad_id] * pad)
        labels.append(lbl + [-100] * pad)
        attention.append([1] * len(ids) + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids),
        "labels": torch.tensor(labels),
        "attention_mask": torch.tensor(attention),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    parser.add_argument("--data", type=Path, default=Path("data/processed/sft/train.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/models/manufacturing-lora"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--log-every", type=int, default=10)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    pairs = load_pairs(args.data)
    if not pairs:
        raise SystemExit(f"no SFT pairs in {args.data} - run `python -m spindle make-sft` first")

    tokenizer = AutoTokenizer.from_pretrained(args.base)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.base)
    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules="all-linear",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    encoded = [enc for pair in pairs if (enc := encode_pair(tokenizer, pair, args.max_len))]
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr
    )

    model.train()
    step = 0
    started = time.time()
    running = 0.0
    for _epoch in range(args.epochs):
        random.shuffle(encoded)
        for start in range(0, len(encoded), args.batch_size):
            batch = collate(encoded[start : start + args.batch_size], tokenizer.pad_token_id)
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            )
            optimizer.step()
            optimizer.zero_grad()
            step += 1
            running += float(loss.detach())
            if step % args.log_every == 0:
                elapsed = time.time() - started
                print(
                    f"step {step:4d}  loss {running / args.log_every:.4f}  "
                    f"{elapsed:.0f}s  ({step / elapsed:.2f} steps/s)",
                    flush=True,
                )
                running = 0.0
            if step >= args.max_steps:
                break
        if step >= args.max_steps:
            break

    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    (args.out / "training.json").write_text(
        json.dumps(
            {
                "base": args.base,
                "data": str(args.data),
                "steps": step,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "max_len": args.max_len,
                "lr": args.lr,
                "seconds": round(time.time() - started, 1),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"saved adapter -> {args.out} ({step} steps)")


if __name__ == "__main__":
    main()
