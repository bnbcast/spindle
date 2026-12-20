"""Fine-tune classification heads on frozen base-model features.

One forward pass per example caches both last-token and mean-pooled hidden
states; each head then trains in seconds. Much faster than generative LoRA
on CPU.

    .venv\\Scripts\\python training/train_head.py
    .venv\\Scripts\\python training/train_head.py --model HuggingFaceTB/SmolLM2-135M-Instruct
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

LETTERS = ["A", "B", "C", "D"]


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def format_prompt(tokenizer, prompt: str) -> str:
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
    return prompt + "\nAnswer: "


def pooled_hidden(model, tokenizer, prompt: str, max_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    ids = tokenizer(format_prompt(tokenizer, prompt), add_special_tokens=False)["input_ids"]
    ids = ids[-max_len:]  # left-truncate: keep the question and options
    tensor = torch.tensor([ids])
    with torch.inference_mode():
        out = model(input_ids=tensor, output_hidden_states=True)
    hidden = out.hidden_states[-1][0].float()
    return hidden[-1], hidden.mean(dim=0)


def collect(
    model, tokenizer, rows: list[dict], max_len: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    last, mean, labels = [], [], []
    for index, row in enumerate(rows):
        last_vec, mean_vec = pooled_hidden(model, tokenizer, row["prompt"], max_len)
        last.append(last_vec)
        mean.append(mean_vec)
        labels.append(LETTERS.index(row.get("answer") or row.get("response")))
        if (index + 1) % 100 == 0:
            print(f"  encoded {index + 1}/{len(rows)}", flush=True)
    return torch.stack(last), torch.stack(mean), torch.tensor(labels)


def train_head(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_eval: torch.Tensor,
    y_eval: torch.Tensor,
    *,
    epochs: int,
    lr: float,
    seed: int = 13,
) -> tuple[torch.nn.Linear, torch.Tensor, float]:
    torch.manual_seed(seed)
    mean = x_train.mean(dim=0)
    std = x_train.std(dim=0) + 1e-6
    x_train = (x_train - mean) / std
    x_eval = (x_eval - mean) / std

    head = torch.nn.Linear(x_train.shape[1], len(LETTERS))
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.05)
    for epoch in range(epochs):
        logits = head(x_train)
        loss = F.cross_entropy(logits, y_train)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 100 == 0:
            train_acc = (logits.argmax(-1) == y_train).float().mean().item()
            print(f"  epoch {epoch + 1}/{epochs} loss {loss.item():.4f} train {train_acc:.1%}")

    with torch.no_grad():
        predictions = head(x_eval).argmax(-1)
    accuracy = (predictions == y_eval).float().mean().item()
    head.eval_features = (mean, std)  # type: ignore[attr-defined]
    return head, predictions, accuracy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="EleutherAI/pythia-70m-deduped")
    parser.add_argument("--train", default="data/processed/sft/train_mc.jsonl")
    parser.add_argument("--eval", default="data/processed/eval/manufacturing.jsonl")
    parser.add_argument("--out", default="models/head.pt")
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-eval", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(13)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model)
    model.eval()

    train_rows = read_jsonl(args.train)
    if args.limit_train:
        train_rows = train_rows[: args.limit_train]
    eval_rows = read_jsonl(args.eval)
    if args.limit_eval:
        eval_rows = eval_rows[: args.limit_eval]

    print(f"encoding {len(train_rows)} train / {len(eval_rows)} eval examples")
    last_train, mean_train, y_train = collect(model, tokenizer, train_rows, args.max_len)
    last_eval, mean_eval, y_eval = collect(model, tokenizer, eval_rows, args.max_len)

    results = {}
    for name, x_train, x_eval in (
        ("last", last_train, last_eval),
        ("mean", mean_train, mean_eval),
    ):
        print(f"[{name}] head")
        head, predictions, accuracy = train_head(
            x_train, y_train, x_eval, y_eval, epochs=args.epochs, lr=args.lr
        )
        results[name] = (head, predictions, accuracy)
        print(f"[{name}] eval: {accuracy:.1%}")

    best = max(results, key=lambda name: results[name][2])
    head, predictions, accuracy = results[best]
    print(f"best head: {best} at {accuracy:.1%}")

    by_task: dict[str, list[bool]] = {}
    rows_out = []
    for row, prediction, gold in zip(eval_rows, predictions.tolist(), y_eval.tolist()):
        task = row.get("task", "")
        by_task.setdefault(task, []).append(prediction == gold)
        rows_out.append(
            {
                "id": row["id"],
                "task": task,
                "prediction": LETTERS[prediction],
                "answer": LETTERS[gold],
                "correct": prediction == gold,
            }
        )
    for task, flags in sorted(by_task.items()):
        print(f"  {task:<22} {sum(flags)}/{len(flags)} ({sum(flags) / len(flags):.1%})")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    mean, std = head.eval_features  # type: ignore[misc]
    torch.save(
        {
            "pool": best,
            "state": head.state_dict(),
            "mean": mean,
            "std": std,
            "model": args.model,
            "eval_accuracy": accuracy,
        },
        out,
    )
    print(f"head saved to {out}")

    report = out.with_name(out.stem + "-predictions.jsonl")
    with report.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows_out:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    print(f"predictions -> {report}")


if __name__ == "__main__":
    main()
