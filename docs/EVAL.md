# Eval

The eval is the real moat: 200 questions a manufacturing expert would actually
ask, each with a gold answer and the page it came from.

## Question format

`data/evals/questions.jsonl`, one object per line:

```json
{
  "id": "q-0001",
  "doc": "<sha256>",
  "type": "spec_lookup",
  "question": "What is the rated power specified in 'XR-200 datasheet'?",
  "answers": ["1.5 kW", "1500 W"],
  "evidence": {"page": 1, "quote": "Rated power: 1.5 kW"},
  "reviewed": false
}
```

- `answers` lists every acceptable answer (raw text and canonical SI form).
- `evidence` is the page + quote a correct answer must come from.
- `reviewed` flips to true only after a human has checked question, answers,
  and evidence. A reviewed-only subset is the trustworthy benchmark.

## Question types (v1)

| Type | Example | What it tests |
| --- | --- | --- |
| `spec_lookup` | "What is the input voltage?" | reading a table line |
| `spec_range` | "What is the operating temperature range?" | range parsing |
| `error_code` | "What does error code E-204 indicate?" | troubleshooting knowledge |

Planned: `maintenance_interval`, `unanswerable` (tests hallucination),
`cross_doc` (same spec across two manuals).

## Predictions format

```json
{"id": "q-0001", "prediction": "1.5 kW", "cited_page": 1}
```

## Scoring

- **exact**: normalized answer matches a gold answer, or the numbers are
  equivalent after unit conversion (e.g. `1500 W` vs `1.5 kW`).
- **contains**: gold answer is a substring of the prediction or vice versa.
- **f1**: SQuAD-style token overlap.
- **citation**: `cited_page` equals the evidence page.

The headline metric is **exact**; f1 is a tiebreaker and citation is a
separate axis (a right answer for the wrong reason is not right).

## Baseline protocol

1. Generate the question set: `python -m spindle eval-gen --target 200`.
2. Review every question by hand, set `reviewed: true`.
3. Run the general baseline model and save predictions JSONL.
4. Run the fine-tuned model on the same questions.
5. `python -m spindle eval-score --predictions <file>` for both.
6. The goal is met when the fine-tuned model is **+15 exact points** over the
   baseline on the reviewed subset, with everything running offline.

## Evidence rule

A question is only valid if its gold answer appears verbatim (or in an
equivalent unit) in the document at the cited page. Auto-generated questions
carry `reviewed: false` until checked.
