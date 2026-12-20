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


def encode_example(tokenizer, prompt: str, response: str, max_len: int) -> dict | None:
    if getattr(tokenizer, "chat_template", None):
        prompt_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
    else:  # base models without a chat template
        prompt_text = prompt + "\nAnswer: "
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    response_ids = tokenizer(response + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
    if not response_ids or len(response_ids) >= max_len:
        return None
    # Keep the response intact and cut the prompt from the left (context tail wins).
    prompt_ids = prompt_ids[-(max_len - len(response_ids)) :]
    input_ids = prompt_ids + response_ids
    labels = [-100] * len(prompt_ids) + list(response_ids)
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
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--max-pairs", type=int, default=0)
    parser.add_argument("--data-offset", type=int, default=0)
    parser.add_argument(
        "--init-adapter", default="", help="continue training from an existing LoRA adapter"
    )
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    parser.add_argument(
        "--target-modules",
        default="all-linear",
        help="'all-linear' (any architecture) or a comma-separated module list",
    )
    parser.add_argument("--save-every", type=int, default=0, help="checkpoint every N optimizer steps")
    parser.add_argument("--no-grad-checkpointing", action="store_true")
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    if args.init_adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
    else:
        target = args.target_modules
        if target != "all-linear":
            target = [name.strip() for name in target.split(",") if name.strip()]
        lora = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=target,
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora)
    model.config.use_cache = False
    if not args.no_grad_checkpointing:
        model.gradient_checkpointing_enable()
        try:
            model.enable_input_require_grads()
        except AttributeError:
            model.base_model.model.enable_input_require_grads()
    model.train()
    model.print_trainable_parameters()

    pairs = read_jsonl(args.data)
    if args.data_offset:
        pairs = pairs[args.data_offset :]
    if args.max_pairs:
        pairs = pairs[: args.max_pairs]
    examples = [
        encode_example(tokenizer, pair["prompt"], pair["response"], args.max_len) for pair in pairs
    ]
    examples = [example for example in examples if example is not None]
    print(f"training on {len(examples)} examples")
    if not examples:
        raise SystemExit("no training examples - run `spindle make-sft` first")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr
    )
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    steps_per_epoch = max(1, (len(examples) + args.batch_size - 1) // args.batch_size // args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * 0.1))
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
                if optimizer_step < warmup_steps:
                    warmup_lr = args.lr * (optimizer_step + 1) / warmup_steps
                    for group in optimizer.param_groups:
                        group["lr"] = warmup_lr
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                optimizer.zero_grad()
                optimizer_step += 1
                if args.save_every and optimizer_step % args.save_every == 0:
                    model.save_pretrained(args.out)
                    print(f"checkpoint saved at step {optimizer_step}")
                if optimizer_step % 10 == 0:
                    print(
                        f"epoch {epoch} step {optimizer_step}/{total_steps} "
                        f"loss {loss.item() * args.grad_accum:.4f}"
                    )

    out = Path(args.out)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    print(f"saved LoRA adapter to {out}")


if __name__ == "__main__":
    main()
