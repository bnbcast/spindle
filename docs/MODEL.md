# Model

Small, owned, offline: a compact open-weight base model fine-tuned on our corpus.

## Setup

- **Base model**: `HuggingFaceTB/SmolLM2-135M-Instruct` (small enough to train and
  serve on a laptop CPU; swap via `--model`).
- **Fine-tuning**: LoRA (r=16, alpha=32) on all attention + MLP projections, SFT on
  the train split only.
- **Eval**: multiple-choice items from held-out documents
  (`data/processed/eval/manufacturing.jsonl`, built by `spindle make-eval`), so
  grading is deterministic and needs no judge model.
- **Baseline**: the same base model, zero-shot, same prompts. The only difference
  is the adapter.

## Commands

```bash
python -m spindle make-eval --per-task 100
python -m spindle make-sft
.venv\Scripts\python training/check_env.py
.venv\Scripts\python training/eval_model.py --out reports/baseline.jsonl
.venv\Scripts\python training/train_lora.py
.venv\Scripts\python training/eval_model.py --adapter models/assistant-lora --out reports/finetuned.jsonl
```

## Success criterion

Fine-tuned accuracy minus baseline accuracy >= **+15 points** on the eval,
with the model running fully offline after the initial weight download.

## Results

| Run | Model | Eval items | Accuracy | Date |
| --- | --- | --- | --- | --- |
| baseline | SmolLM2-135M-Instruct | 21 | 33.3% (7/21) | 2026-12-20 |
| fine-tuned | + LoRA (200 pairs, free-form) | 21 | 33.3% (7/21) | 2026-12-20 |
| baseline | SmolLM2-135M-Instruct | 200 | 29.0% (58/200) | 2026-12-20 |
| fine-tuned | + LoRA (200 pairs, MC-format) | 200 | 29.5% (59/200) | 2026-12-20 |
| baseline | Pythia-70M | 200 | 24.0% (48/200) | 2026-12-20 |
| fine-tuned | Pythia-70M + LoRA (800 pairs, 3 epochs) | 200 | 25.0% (50/200) | 2026-12-20 |
| fine-tuned | Pythia-70M + linear head | 200 | 27.5% (55/200) | 2026-12-20 |
| fine-tuned | SmolLM2-135M + head (last/mean pooling) | 200 | pending | 2026-12-20 |

Fill this in from `eval_model.py` output; keep the raw predictions in `reports/`.

## Notes

- `data/processed/eval` and `data/processed/sft` are derived artifacts: regenerate
  them from the corpus, never edit by hand.
- Eval documents are held out (val/test splits) and SFT pairs come from the train
  split, so a good score cannot come from leakage.
- If the eval is too easy or too noisy, fix the eval first - see `docs/EVAL.md`.
