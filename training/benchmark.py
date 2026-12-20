"""Measure TTFT and TPS for local inference.

    .venv\\Scripts\\python training/benchmark.py --model EleutherAI/pythia-70m-deduped
    .venv\\Scripts\\python training/benchmark.py --model HuggingFaceTB/SmolLM2-135M-Instruct --tokens 32

TTFT: wall time of the first forward pass (prompt prefill).
TPS: generated tokens per second afterwards.
Run it when nothing else is using the CPU for meaningful numbers.
"""

from __future__ import annotations

import argparse
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT = (
    "Datasheet excerpt:\nInput voltage: 24 VDC\nRated power: 1.5 kW\n\n"
    "What is the input voltage?\nA) 12 V\nB) 24 V\nC) 48 V\nD) 120 V\n"
    "Answer with the letter only."
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="EleutherAI/pythia-70m-deduped")
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--prompt", default=PROMPT)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model)
    model.eval()

    inputs = tokenizer(args.prompt, return_tensors="pt")
    prompt_tokens = inputs["input_ids"].shape[1]

    # Warm up allocators, then time a fresh prefill.
    with torch.inference_mode():
        model(**inputs)

    start = time.perf_counter()
    with torch.inference_mode():
        model(**inputs)
    ttft = time.perf_counter() - start

    start = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=args.tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    elapsed = time.perf_counter() - start
    generated = output.shape[1] - prompt_tokens

    print(f"model        {args.model}")
    print(f"prompt       {prompt_tokens} tokens")
    print(f"TTFT         {ttft * 1000:.0f} ms")
    print(f"TPS          {generated / elapsed:.1f} tokens/s ({generated} tokens in {elapsed:.2f}s)")


if __name__ == "__main__":
    main()
