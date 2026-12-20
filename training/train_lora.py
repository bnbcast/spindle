"""LoRA supervised fine-tuning for the manufacturing assistant.

Run inside the project venv:

    .venv\\Scripts\\python training/train_lora.py --data data/processed/sft/train.jsonl

The adapter is written to models/assistant-lora (git-ignored).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def encode_example(tokenizer, prompt: str, response: str, max_len: int) -> dict:
    prompt_text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    )
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full = tokenizer(
        prompt_text + response + tokenizer.eos_token,
        add_special_tokens=False,
        truncation=True,
        max_length=max_len,
    )
    input_ids = full["input_ids"]
    labels = list(input_ids)
    for index in range(min(len(prompt_ids), len(labels))):
        labels[index] = -100  # only the response contributes to the loss
    return {"input_ids": input_ids, "labels": labels, "attention_mask": [1] * len(input_ids)}


def collate(batch: list[dict], pad_id: int) -> dict:
    width = max(len(row["input_ids"]) for row in batch)
    padded = {"input_ids": [], "labels": [], "attention_mask": []}
    for row in batch:
        pad = width - len(row["input_ids"])
        padded["input_ids"].append(row["input_ids"] + [pad_id] * pad)
        padded["labels"].append(row["labels"] + [-100] * pad)
        padded["attention_mask"].append(row["attention_mask"] + [0] * pad)
    return {key: torch.tensor(value, dtype=torch.long) for key, value in padded.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    parser.add_argument("--data", default="data/processed/sft/train.jsonl")
    parser.add_argument("--out", default="models/assistant-lora")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--max-pairs", type=int, default=0)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.model)
    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=TARGET_MODULES,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.train()
    model.print_trainable_parameters()

    pairs = read_jsonl(args.data)
    if args.max_pairs:
        pairs = pairs[: args.max_pairs]
    examples = [
        encode_example(tokenizer, pair["prompt"], pair["response"], args.max_len) for pair in pairs
    ]
    examples = [example for example in examples if len(example["input_ids"]) > 2]
    print(f"training on {len(examples)} examples")
    if not examples:
        raise SystemExit("no training examples - run `spindle make-sft` first")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr
    )
    micro_step = 0
    optimizer_step = 0
    for epoch in range(args.epochs):
        random.shuffle(examples)
        for start in range(0, len(examples), args.batch_size):
            batch = collate(examples[start : start + args.batch_size], tokenizer.pad_token_id)
            loss = model(**batch).loss / args.grad_accum
            loss.backward()
            micro_step += 1
            if micro_step % args.grad_accum == 0:
                optimizer.step()
                optimizer.zero_grad()
                optimizer_step += 1
                if optimizer_step % 10 == 0:
                    print(
                        f"epoch {epoch} step {optimizer_step} "
                        f"loss {loss.item() * args.grad_accum:.4f}"
                    )

    out = Path(args.out)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    print(f"saved LoRA adapter to {out}")


if __name__ == "__main__":
    main()
