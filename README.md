## Project Commands

Run modules from the project root in the following order:

### 1. Setup & Prompt Generation

- `python -m src.test_apis` — Verifies API connectivity.
- `python -m src.prompts` — Builds and saves the evaluation prompt set across topic categories.

### 2. Baseline Generation & Claim Verification

- `python -m src.generate_baseline` — Generates initial model responses for each prompt.
- `python -m src.extract_claims` — Decomposes baseline responses into standalone atomic claims.
- `python -m src.retrieve_evidence` — Retrieves top Wikipedia passages for each extracted claim.
- `python -m src.verify_claims` — Evaluates each atomic claim against retrieved passages and assigns `SUPPORTED` or `UNSUPPORTED` verdicts.
- `python -m src.summarize_verdicts` — Aggregates baseline claim support rates, response scores, and stage metrics.

### 3. Post-Hoc Revision

- `python -m src.revise_answers` — Edits or trims baseline responses based on verification results to improve groundedness.
- `python -m src.summarize_revisions` — Computes text-edit, length-ratio, post-revision verification summaries, and compute overhead.

* `python -m src.summarize_revised_verdicts` — Aggregates post-revision claim support rates, response scores, and stage-level call, token, and latency overhead from revised claim verdicts.

### 4. Human Evaluation

- `python -m src.prepare_human_review` — Samples claims and prepares the human annotation worksheet.
- `python -m src.fill_human_review` — Populates human factual correctness labels for the sampled claims.
- `python -m src.summarize_human_review` — Calculates human-model agreement rates and categorizes verification disagreements.

### 5. Exports & Qualitative Examples

- `python -m src.export_readable_txts` — Exports human-readable text files of prompts, claims, evidence, and verdicts from structured run outputs.
- `python -m src.export_rarr_examples` — Extracts side-by-side before-and-after revision examples for qualitative analysis.
