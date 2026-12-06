# Gemini 4 Evaluation Tooling

`mathocr/gemini.py` and `scripts/gemini_eval.py` provide budgeted Gemini 4
tooling for leaderboard transcription and formula-equivalence judging using the
`google-genai` SDK.

## Allowed Models and Pricing

Only three Gemini 4 models are permitted (Flash and older generations are
rejected by `mathocr/gemini.py`):

| Model | Input (USD / 1M tokens) | Output incl. thinking (USD / 1M tokens) | Typical role |
|---|---:|---:|---|
| `gemini-4-hydrogen` | $1.50 | $7.50 | Equivalence judge |
| `gemini-4-neon` | $3.00 | $15.00 | Leaderboard row |
| `gemini-4-carbon` | $4.00 | $20.00 | Optional small upper-bound check |

- Images are billed at the input rate (`media_resolution=high` is 1,120 tokens;
  `medium` is 560; `low` is 280).
- Thinking tokens are billed at the output rate. All calls use
  `thinking_level=low`.

## Setup

Install the SDK and export your API key (paid billing project; the key is read
only from `GEMINI_API_KEY` and is never logged or written to disk):

```bash
pip install google-genai
export GEMINI_API_KEY="your-key-here"
```

## Safety Defaults

- **Dry-run by default:** `scripts/gemini_eval.py` estimates tokens and USD cost
  without making any network call unless `--execute` is passed.
- **Hard budget cap:** `--max-usd` is checked *before* every API call using a
  conservative estimate (default `+2,000` thinking tokens per call). Warnings
  are logged at 50% and 80% of the cap, and every call is appended to a JSONL
  cost ledger (`<out>/cost_ledger.jsonl`).
- **No training labels:** Output paths and ledger paths under `data/` are
  refused so Gemini outputs are never written into training data.

## Usage

### Leaderboard transcription

Estimate cost first (zero spend):

```bash
python scripts/gemini_eval.py leaderboard \
  --data data/sample \
  --out results/gemini4_neon_20 \
  --model gemini-4-neon \
  --limit 20 \
  --max-usd 3.50
```

Run with `--execute` to transcribe images, write `<out>/<source>.jsonl`,
`<out>/metrics.json`, `<out>/table.md`, and `<out>/cost_ledger.jsonl`, and
print the same Markdown table shape as `scripts/evaluate.py`:

```bash
python scripts/gemini_eval.py leaderboard \
  --data data/sample \
  --out results/gemini4_neon_20 \
  --model gemini-4-neon \
  --limit 20 \
  --max-usd 3.50 \
  --execute
```

Pass `--no-compile` if `pdflatex` is not installed.

### Equivalence judge

Given predictions JSONL (`{id, ref, hyp}` rows), estimate cost on disagreements
only:

```bash
python scripts/gemini_eval.py judge \
  --predictions results/zero_shot_qwen3vl2b_cpu \
  --data data/sample \
  --out results/judge_hydrogen \
  --model gemini-4-hydrogen \
  --disagreements-only \
  --limit 80 \
  --max-usd 2.00
```

Add `--execute` to write `<out>/judge_verdicts.jsonl`, `<out>/judge_metrics.json`,
and print the agreement summary table.

## Cost Examples

Estimates below assume `media_resolution=high` (1,120 image tokens) and
`thinking_level=low`:

| Workload | Model | Calls | At +500 thinking | At +2,000 thinking |
|---|---|---:|---:|---:|
| Leaderboard (20 × 4 sources) | `gemini-4-neon` | 80 | ~$1.06 | ~$2.86 |
| Eval judge (disagreements) | `gemini-4-hydrogen` | 80 | ~$0.60 | ~$1.50 |
| Optional upper-bound check | `gemini-4-carbon` | 20 | ~$0.35 | ~$0.95 |
