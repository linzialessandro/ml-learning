# Roadmap (Dec 2026)

Checked on 2026-12-05. This is a plan, not a run log. It does not itself
spend Colab CU or Gemini credits.

v1 training (Qwen3-VL-2B-Instruct LoRA on
[linzialessandro/math-ocr-data](https://huggingface.co/datasets/linzialessandro/math-ocr-data))
has a 20 CU budget and runs in parallel. These five workstreams sit
alongside that training, not instead of it.

## Order and two-to-three-week timeline

About 1–2 hours on a weekday, 3–4 hours across a weekend. Dates assume
work starts the week of 2026-12-07.

| When | What | Why this order |
|---|---|---|
| Week 1 | **2. Fairer eval** (render check first, no Gemini required). Then a **1. label-cleaning pilot** of 120 stratified train images | Honest scores should be ready for the remaining GPU sessions. The same Gemini I/O helper serves cleaning and the judge |
| Week 1–2 | Finish v1 training; score the fine-tune with the new metrics | Current labels stay until a cleaned manifest exists |
| Week 2 | **3. Public leaderboard** on a fixed held-out subset (500–1,000 images per source for our models; Gemini rows use a 20-per-source prefix) | Same protocol, one table in `results/` |
| Week 2–3 | **5. GGUF** of the merged model on a local CPU (0 CU). Prove the mmproj path on the official base GGUF first | Conversion does not need a published repo |
| Week 2–3 | **4. Lines and pages**: license survey + synthetic multi-line pages from data we already have. No Gemini pseudo-labels | Real page training is a new CU decision, after v1 numbers exist |
| Later milestone | Public model, GGUF, and Space; any Gemini spend above the envelope below; page-level Colab training | See [Project gates and milestones](#project-gates-and-milestones) |

## Budget

### Colab CU

Rates used here: T4 1.5 CU/h (planning), L4 2.33 CU/h (read 2026-12-02).
Monthly allowance: 200 CU. Already used on earlier work: about 6.8 CU.
Current approval for v1 math-OCR training: 20 CU.

| Workstream | Colab CU | Notes |
|---|---:|---|
| 1. Label cleaning | 0 | Box / CPU only |
| 2. Fairer eval | 0, optionally 0.5–1.5 | Metric code is CPU. Re-running model inference can ride a planned training session or use a short T4 |
| 3. Leaderboard | 0–2 | pix2tex and base Qwen already have 100-image CPU numbers; TexTeller and the fine-tune may need a short T4. Folded into a planned training session this stays inside the 20 CU cap; a dedicated eval runtime is a later session in that budget |
| 4. Lines and pages (research + synthetic data) | 0 | Box / CPU |
| 4. Lines and pages (optional later training) | 8–12 on T4 (estimate) | **Outside** the 20 CU v1 training budget; a later phase |
| 5. Mac GGUF and HF demo | 0 | Box CPU + Hugging Face; no Colab |

v1 training (20 CU budget) plus workstreams 1–3 and 5 is at most about
22 CU, plus the 6.8 CU already spent, still under 15% of the 200 CU month
and under the 45 / 60 CU project alerts. Page-level training would add
about 8–12 CU as a later phase. The project budget policy (see
[gpu-plan.md](gpu-plan.md)) is to flag a session at 50% and 80% of its CU
cap, and the project as a whole if the total passes 45 CU.

### Gemini API: models and prices

The current Gemini generation is **Gemini 4**. Its text+image models are
named Hydrogen, Neon, and Carbon, not Flash. This plan uses only those
three. Gemini 3.x Flash and all Flash-Lite models are excluded by choice.

Sources, fetched 2026-12-05 (Europe/Rome):

- Models: [https://ai.google.dev/gemini-api/docs/models](https://ai.google.dev/gemini-api/docs/models)
- Per-model pages: [Hydrogen](https://ai.google.dev/gemini-api/docs/models/gemini-4-hydrogen),
  [Neon](https://ai.google.dev/gemini-api/docs/models/gemini-4-neon),
  [Carbon](https://ai.google.dev/gemini-api/docs/models/gemini-4-carbon)
- Pricing: [https://ai.google.dev/gemini-api/docs/pricing](https://ai.google.dev/gemini-api/docs/pricing)
- Thinking: [https://ai.google.dev/gemini-api/docs/thinking](https://ai.google.dev/gemini-api/docs/thinking)
- Image tokens: [https://ai.google.dev/gemini-api/docs/media-resolution](https://ai.google.dev/gemini-api/docs/media-resolution)
  and [https://ai.google.dev/gemini-api/docs/tokens](https://ai.google.dev/gemini-api/docs/tokens)
- Changelog: [https://ai.google.dev/gemini-api/docs/changelog](https://ai.google.dev/gemini-api/docs/changelog)
- Model cards (vision notes): [Hydrogen](https://deepmind.google/models/model-cards/gemini-4-hydrogen/)
  (12 Nov 2026), [Neon](https://deepmind.google/models/model-cards/gemini-4-neon/)
  (18 Nov 2026), [Carbon](https://deepmind.google/models/model-cards/gemini-4-carbon/)
  (10 Nov 2026)

A paid-tier `GET` of `https://generativelanguage.googleapis.com/v1beta/models`
(header only, no generate calls) on 2026-12-05 showed all three IDs:
`models/gemini-4-hydrogen`, `models/gemini-4-neon`, and
`models/gemini-4-carbon` (also `models/gemini-4-argon`, which is deprecated
and is not in the plan).

Paid-tier standard rates, USD per 1M tokens, as listed on 2026-12-05. There
is **no posted price change on 2027-01-01** for these three models (the
December introductory cut applied to Gemini 3.8 Flash, which we are not
using). I am not inventing a later rate. Images are billed at the model's
**input** price; thinking tokens are billed at the **output** price.

| Model | API id | Input | Output (incl. thinking) | Implicit cache | Free tier | Notes |
|---|---|---:|---:|---:|---|---|
| Gemini 4 Hydrogen | `gemini-4-hydrogen` | $1.50 | $7.50 | $0.075 | Yes (paid rate is the one we use) | Speed and efficiency; 1M context; Batch / Flex / Priority supported |
| Gemini 4 Neon | `gemini-4-neon` | $3.00 | $15.00 | $0.15 | No | Frontier-level, faster end-to-end than Carbon; 1M context; same consumption options |
| Gemini 4 Carbon | `gemini-4-carbon` | $4.00 | $20.00 | $0.20 | No | Most capable Gemini 4 reasoning model; 1M context; same consumption options |

Thinking cannot be turned off on Gemini 4. The
[thinking guide](https://ai.google.dev/gemini-api/docs/thinking) (fetched
2026-12-05) says `minimal` is **not supported** on Gemini 4. Allowed
levels and defaults:

| Model | Default | Allowed levels |
|---|---|---|
| `gemini-4-hydrogen` | `high` | `low`, `medium`, `high`, `xhigh` |
| `gemini-4-neon` | `high` | `low`, `medium`, `high`, `xhigh` |
| `gemini-4-carbon` | `medium` | `low`, `medium`, `high` (no `xhigh`) |

`low` is the cheapest official setting ("fewest tokens, lowest latency").
The plan **must** set `thinking_level=low` on every volume call; leaving
the default (`high` on Hydrogen and Neon) will burn the credits. The
docs do not publish a typical thinking-token count at `low` or `high`, so
the dollar table below uses two **planning assumptions**, not official
figures. The first 10 paid calls will be used only to read `usage`
(including `total_thought_tokens`) and to revise the budget before any
larger pass. A row with 0 thinking tokens is a lower bound only; it is
not achievable on Gemini 4.

For formula OCR we plan `media_resolution=high` (or the default,
`unspecified`), which the Gemini 4 table lists as **1,120 image tokens**.
`medium` is 560 and `low` is 280; those are cheaper and can be tried after
a quality check, but the official guidance is `high` for most image
analysis. Plus ~350 text tokens (prompt and the current label) for
cleaning/judge, or ~200 text tokens for a transcription. Visible output
is assumed to be 200 tokens (structured verdict) or 120 tokens (LaTeX).
Do not reuse Qwen image-token counts; that is a different tokenizer.

Cost per call at `media_resolution=high` (1,120 image tokens):

Cleaning / judge (1,470 input tokens, 200 visible output + thinking):

| Model | 0 thinking (lower bound only) | +500 thinking (assumption) | +2,000 thinking (assumption) |
|---|---:|---:|---:|
| `gemini-4-hydrogen` | $0.003705 | $0.007455 | $0.018705 |
| `gemini-4-neon` | $0.007410 | $0.014910 | $0.037410 |
| `gemini-4-carbon` | $0.009880 | $0.019880 | $0.049880 |

Leaderboard transcription (1,320 input tokens, 120 visible output + thinking):

| Model | 0 thinking (lower bound only) | +500 thinking (assumption) | +2,000 thinking (assumption) |
|---|---:|---:|---:|
| `gemini-4-hydrogen` | $0.002880 | $0.006630 | $0.017880 |
| `gemini-4-neon` | $0.005760 | $0.013260 | $0.035760 |
| `gemini-4-carbon` | $0.007680 | $0.017680 | $0.047680 |

A full pass over the 63,700 training images does not fit in $10 on any
Gemini 4 model, even at the lower bound (~$236 on Hydrogen). Sample sizes
are therefore smaller than in the first draft of this roadmap.

**Recommendation.** (a) Cleaning pilot and eval judge:
`gemini-4-hydrogen` at `thinking_level=low` and `media_resolution=high`.
It is the cheapest Gemini 4 model, accepts images, and is the one the
docs describe as built for speed and high-throughput work. (b) Leaderboard
row: `gemini-4-neon` at the same settings, on a 20-image-per-source
prefix, so the public table compares against a frontier-level model
without spending the whole credit envelope. `gemini-4-carbon` is kept as
an optional 20-image upper bound only if the first-10 calibration leaves
enough headroom; it is not a volume model here.

**Vision / OCR notes from official cards**, not from a math-OCR benchmark.
All three model pages list Image (and PDF / video / audio) as inputs and
text as output. The DeepMind cards report multimodal scores
(Chartography, and for Hydrogen also MKA; Carbon also Blueprint-Bench 2)
but **do not publish a handwritten-math or formula-OCR number**
(MathWriting, CROHME, or similar). Neon’s card describes image-to-text
performance as comparable to Hydrogen. Carbon’s card additionally
mentions “strong visual design, spatial reasoning, and attention to
environmental detail.” Our own leaderboard is the measurement that
matters for this repo.

### Planned Gemini spend (inside ~$10 of AI Studio credits)

Sample sizes were shrunk so the basket still fits if thinking uses about
2,000 tokens per call. If the first 10 calls show far fewer thinking
tokens, the remaining credit envelope can enlarge the samples.

| Item | Model | Calls (was → now) | At +500 thinking | At +2,000 thinking |
|---|---|---|---:|---:|
| Cleaning pilot, stratified train images | Hydrogen | 500 → **120** | $0.89 | $2.24 |
| Eval judge, disagreements only | Hydrogen | ~1,000 → **80** | $0.60 | $1.50 |
| Leaderboard: Gemini as a system, 20 images × 4 sources | Neon | 4,000 → **80** | $1.06 | $2.86 |
| **Planned total** | | | **about $2.55** | **about $6.60** |
| Optional Carbon upper bound, 20 images, only after calibration | Carbon | 0 → 20 | +$0.35 | +$0.95 |
| Headroom until $10 | | | leave ~$7 | leave ~$3 |

An expanded cleaning pass is **not** in the planned total (it was up to
2,000 extra images in the first draft). It would need a cap stated from the remaining credits after calibration,
and sits outside the planned total above.

The Batch API is listed as a 50% reduction on the paid tier, and all
three models list `batchGenerateContent`. Estimates above use **standard**
rates, not the batch discount.

Rules:

- The project flags spend at **$5** (50%) and **$8** (80%) of the $10
  credits, and stops at $10. Work past the credits is outside this plan.
- Confirm the remaining credit balance in AI Studio before the first call.
  Access the API through a Cloud project with an active billing account so
  the calls are [Paid Services](https://ai.google.dev/gemini-api/docs/terms)
  (effective 2026-03-23). On unpaid quota, Google may use prompts and
  responses to improve its products. (In the EEA the paid data-use terms
  also apply to unpaid quota, but a public demo that calls Gemini still
  requires Paid Services.)
- No free-tier reliance for this project, no Grounding with Google Search
  (extra per-query fees), and no API spend in this planning PR.
- This document made no generate calls; the models list above was a `GET`
  only.

## 1. Gemini label cleaning

**Goal.** Estimate how often a training label does not match the image, and
produce a cleaned-split manifest that drops or flags those rows. Never
overwrite the original dataset.

**Method.** Stratified sample of **120** training images (across
MathWriting, CROHME, IM2LATEX, and the photo-like augmentation flag).
Send image + current normalized label to `gemini-4-hydrogen` with
`thinking_level=low` and `media_resolution=high`, and ask for a structured
verdict (`match` / `mismatch` / `uncertain`, short reason, optional
suggested LaTeX). Spot-check 50 verdicts by hand, including every
mismatch. Report a noise rate with a confidence interval per source
before any larger pass.

Replacement labels from Gemini are **not** written into training targets.
See the terms note in workstream 4. The manifest may only drop or flag a
row, or keep the original label.

**Deliverable.** `data/manifests/train-cleaned-v1.jsonl` (or the same on
the Hub dataset as a new config), listing `id`, source, verdict, and
action (`keep` / `drop` / `flag`). Original parquet/rows stay intact. A
short note in `results/label_cleaning/` with the noise rates.

**Success metric.** Pilot finished inside the dollar cap above; at least
50 human-reviewed verdicts; a per-source noise rate. A cleaned training
run is a later decision, not part of the pilot.

**Cost.** 0 CU. Gemini about $0.89 if thinking is ~500 tokens, about $2.24
if thinking is ~2,000 tokens, on 120 Hydrogen calls.

**Dependencies.** Public train split; a Gemini API key on a billed Cloud
project; a small `scripts/gemini_label_check.py` (new).

**Scope.** The first paid Gemini spend is the 120-image Hydrogen pilot.
A pass beyond that, or writing Gemini text into training targets (not
planned), is outside this envelope.

## 2. Fairer eval

**Goal.** Show how far normalized exact match underestimates a
"visually the same formula" score.

**Method.** Keep today's metrics (normalized exact match, CER, token edit,
BLEU-4, pdflatex compile rate in [mathocr/metrics.py](../mathocr/metrics.py)).
Add a **render check**: compile both reference and hypothesis with the
existing `pdflatex` path, rasterize the math display, and compare the
images (normalized Hamming / SSIM on a tight crop; exact pixel match after
normalization is the start). Outcomes:

- exact match → count as correct (render check is a sanity test);
- exact mismatch, renders match → "equivalent";
- exact mismatch, both compile, renders differ → disagreement;
- either side fails to compile → unresolved.

Send only disagreement and unresolved cases to a Gemini judge
(`gemini-4-hydrogen`, `thinking_level=low`, `media_resolution=high`),
capped at **80** calls. The judge sees the image plus both LaTeX strings
and answers equivalent / not / uncertain. It does not see which string is
the reference.

**Deliverable.** `render_match` and `judge_match` columns in
`scripts/evaluate.py`, plus a short report: exact match, render-equivalent
rate, judge-equivalent rate, and the gap (how many exact-match failures
the render check recovers).

**Success metric.** On the same 100-per-source zero-shot predictions already
in `results/`, a published gap number, e.g. "exact 32%, render-equivalent
48% on MathWriting." The new metric is reproducible without Gemini; the
judge is an add-on.

**Cost.** 0 CU for the metric. Gemini about $0.60 at +500 thinking tokens,
about $1.50 at +2,000, for 80 Hydrogen calls. pdflatex runs locally
(TeX Live is not on the Colab image).

**Dependencies.** TeX Live locally (already used for compile rate).
Gemini only for the judge layer.

**Scope.** The render check itself spends no Gemini credits. The judge
layer is the 80 Hydrogen calls budgeted above.

## 3. Public leaderboard

**Goal.** One table, one held-out protocol, five systems, so a reader can
compare them without trusting a blog number.

**Method.** Fixed test lists committed as ID files (500–1,000 images per
source for systems we can run locally, which is already tighter than the
current ±10 points on 100 images). Metrics from workstream 2. Systems:

1. Our fine-tuned Qwen3-VL-2B LoRA (after v1 training);
2. Base `Qwen/Qwen3-VL-2B-Instruct` (100-image CPU numbers already exist;
   rerun on the larger list);
3. pix2tex / LaTeX-OCR (same);
4. [TexTeller](https://github.com/OleehyO/TexTeller) (planned already in
   the README; run once, cache predictions);
5. Gemini: `gemini-4-neon` as the public row, **20 images × 4 sources
   (80 total)**, IDs a prefix of the full list, `thinking_level=low`,
   `media_resolution=high`, same normalization as everyone else. An
   optional 20-image `gemini-4-carbon` upper bound only after calibration.

**Deliverable.** `results/leaderboard/table.md` in this repo (exact,
render-equivalent, CER, compile rate, seconds per image, date, model id).
Predictions stay uncommitted if they are bulky; metrics and IDs are enough
to reproduce. An HF dataset or Space for the table is optional and later.

**Success metric.** Local-model rows filled on the long list; the Gemini
Neon row filled on the 80-image prefix, clearly marked as a subset.

**Cost.** 0–2 CU if TexTeller or the fine-tune eval needs a short T4;
otherwise CPU. Gemini about $1.06 at +500 thinking tokens, about $2.86 at
+2,000, for 80 Neon transcriptions.

**Dependencies.** Workstream 2 metrics; v1 checkpoint for our row; TexTeller
weights.

**Scope.** The Gemini Neon row is the 80 paid calls budgeted above. A
dedicated GPU runtime, if not folded into a planned training session, is
a later session in the 20 CU budget. The 20-image Carbon subsample is
optional and uses leftover credit after calibration.

## 4. Full lines and pages

**Goal.** Move from a single cropped formula to a line or a page of
handwritten or printed math, without mixing in disallowed data.

**Method, in this order.**

1. **Synthetic pages from data we already have (no new license, no Gemini
   labels).** Compose 2–8 IM2LATEX crops onto a blank or lightly ruled
   page (CC0). Separately, compose MathWriting / CROHME inks onto a page
   (still CC BY-NC-SA). The page label is the known labels joined in
   reading order. This is the training path that can actually be started
   in week 2–3.
2. **License-compatible public page data, used only after a written
   license check.** Candidates worth a closer look, and the blockers
   already found on 2026-12-05:

   | Source | Why it looks useful | Verdict (2026-12-05) |
   |---|---|---|
   | CROHME 2019 typeset formula detection (document pages) | Page images, CC BY-NC-SA 3.0 on the [TC11 page](https://tc11.cvc.uab.es/datasets/ICDAR2019-CROHME-TDF_1) | Allowed for non-commercial use; this is printed-page *detection*, not handwritten notes. Worth a loader if the page images are in the package |
   | MathWriting / CROHME matrices and multi-line structures | Already in v1, still single-expression | Use as-is; not a page corpus |
   | OleehyO/latex-formulas, arXiv renders | Printed, already flagged in [datasets.md](datasets.md) | Not pages; arXiv licenses vary; optional later, not v1 |
   | **HME100K** | Phone photos | **Excluded** (no license, children's handwriting) |
   | **M²E** (multi-line exam / workbook photos, often listed as CC BY-NC-4.0) | Real multi-line pages | **Excluded**: described as photos of exam papers and workbooks, i.e. student work |
   | **UniMER-1M / UniMER-Test** ([wanderkid/UniMER_Dataset](https://huggingface.co/datasets/wanderkid/UniMER_Dataset), card says Apache-2.0) | Large MER mix | **Do not use as a whole**: training includes 74,502 HME100K images (the card already tells you to download that part yourself "due to copyright compliance"); the HWE test mixes CROHME and HME100K; the Apache tag understates CROHME's NC-SA |
   | OffRaSHME (ICFHR 2020 scanned expressions) | Offline scans, ~20k | **Unverified license**; do not download or train on it until a public license is found |

3. **Gemini pseudo-labelling of unlabelled pages is not in the plan.** The
   [Gemini API Additional Terms](https://ai.google.dev/gemini-api/docs/terms)
   (effective 2026-03-23) say: "You may not use the Services to develop
   models that compete with the Services (e.g., Gemini API or Google AI
   Studio)." Training our VLM on Gemini-produced LaTeX is the use that
   sits closest to that clause. Using Gemini to *flag* a human or original
   label (workstream 1) or to *judge an eval disagreement* (workstream 2)
   does not write Gemini text into training targets. Page-level
   pseudo-labels would also be expensive (a page at `high` is already
   1,120 image tokens, and may need more than one tile's worth of
   detail) and would not fit the $10 cap at any useful scale.

**Deliverable.** A page-data note (license table above, kept current), a
synthetic-page builder script, and a small train/val sample. Colab training
on pages is a later session plan, with a fresh s/step measurement (pages
are longer than the 134–243 token single-formula figures in
[gpu-plan.md](gpu-plan.md)).

**Success metric.** A license-clean synthetic set of at least a few
thousand pages, plus a zero-shot and a short fine-tune score on a held-out
synthetic page split and on any allowed real page set we actually obtain.

**Cost.** Research and synthesis: 0 CU, $0 Gemini. Optional later training:
about 8–12 CU on a T4 for a first epoch at a lower examples/s than v1
(rough, to be replaced after a 30-step smoke). That is outside the 20 CU
v1 approval.

**Dependencies.** v1 model as the starting point; workstream 2 metrics
(page-level exact match will be even harsher, so the render check matters
more).

**Scope.** New datasets not already listed in [datasets.md](datasets.md),
Gemini use for training labels, and Colab sessions for page training are
outside the v1 plan (page training has its own CU estimate above).

## 5. Mac GGUF and HF demo

**Goal.** Run the fine-tune on a Mac (llama.cpp / LM Studio) and, if
approved, a public Gradio Space.

**Method.** llama.cpp **does** support Qwen3-VL with a separate mmproj
GGUF, as of this check (2026-12-05):

- Support landed in [llama.cpp PR #16780](https://github.com/ggml-org/llama.cpp/pull/16780)
  (merged 2025-10-30). Conversion lives in `conversion/qwen3vl.py`; the
  mmproj file is produced with `convert_hf_to_gguf.py --mmproj` ([issue
  #17264](https://github.com/ggml-org/llama.cpp/issues/17264)).
- Official weights with language GGUF (FP16, Q8_0, Q4_K_M) and mmproj
  (FP16, Q8_0): [Qwen/Qwen3-VL-2B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF).
  Run with `llama-mtmd-cli -m … --mmproj …` or `llama-server` the same way.
- The current [llama.cpp `docs/multimodal.md`](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md)
  pre-quantized list still names Qwen2-VL and Qwen2.5-VL, not Qwen3-VL.
  Treat that list as incomplete. Use a **recent** llama.cpp build, not an
  older LM Studio bundle, and verify on the Mac with the official base
  GGUF before converting our fine-tune.

v1 LoRA is on the language model's attention and MLP projections
([gpu-plan.md](gpu-plan.md)), so the official mmproj may be reusable if
the vision tower is unchanged. Confirm by converting the merged HF model
anyway (`convert_hf_to_gguf.py` for the text weights, `--mmproj` for the
tower) and checking that a handful of test images match GPU/CPU HF
predictions within a small CER. Quantize the language GGUF to Q4_K_M
(and keep a Q8_0 if Q4 quality drops). Delete FP16 intermediates after
the quant is verified (they are re-downloadable).

A Gradio Space would load the merged model or the GGUF, accept one image,
and return LaTeX plus a rendered preview. The Space should run **our**
model only, not call Gemini (a public API client for EEA users must use
Paid Services). Publishing the weights or the Space is not implied by
building the files locally.

**Deliverable.** Conversion script and a short `docs/gguf.md` (commands,
llama.cpp revision, sha256, a 20-image HF-vs-GGUF CER). GGUF files can
be built and checked locally, and kept unpublished, until the public
release milestone below. Space code can live in-tree and stay unpublished.

**Success metric.** Official base GGUF runs on the Mac; fine-tune GGUF
matches HF on the 20-image check; Q4_K_M fits comfortably in laptop RAM
(2B class, plus mmproj).

**Cost.** 0 CU, $0 Gemini. Disk is the real constraint: delete converted
FP16 copies once the quant is checked (they are re-downloadable).

**Dependencies.** Merged HF checkpoint from v1; recent llama.cpp; a Mac
for the final Metal check (conversion and a CPU smoke test can run
locally first).

**Milestone.** Public release of the merged model, the GGUF, and a Space
is planned after v1 beats pix2tex on the held-out evaluation. A published
handwriting model is **CC BY-NC-SA 4.0** with attribution to MathWriting,
CROHME, and IM2LATEX-100K ([datasets.md](datasets.md)).

## Project gates and milestones

Until the paid Gemini work and any extra GPU sessions start, the work
that can proceed is: render-check code, synthetic page composition, GGUF
conversion experiments on the official base model, and documentation.

| Item | Plan |
|---|---|
| First Gemini API spend | Workstream 1 pilot on `gemini-4-hydrogen`, 120 images, with a hard stop once usage is known from the first 10 calls |
| API access | Paid Cloud billing project, not unpaid quota |
| Expanded cleaning beyond 120 images | Only after the pilot noise rate and token calibration, cap stated from remaining credits |
| Gemini-generated LaTeX as training targets | Out of scope |
| Eval judge (80 Hydrogen calls) and Neon leaderboard row (80 calls) | Inside the credit envelope above |
| Optional 20-image Carbon upper bound | Only if calibration leaves enough headroom |
| Public upload of the model, GGUF, or a Space | Milestone after v1 beats pix2tex on the held-out evaluation; license CC BY-NC-SA 4.0 |
| Colab sessions beyond the 20 CU v1 plan, including page training (~8–12 CU) or a dedicated leaderboard GPU | Later phase, with its own CU estimate |
| Datasets not already listed as used in [datasets.md](datasets.md) | Out of scope for v1. HME100K, M²E, and UniMER-as-a-whole are excluded |
| Spend past $10 credits or past the 20 CU v1 cap | Outside this plan |

## Out of scope until the above is done

A 4B upgrade, distillation to SmolVLM-256M, and a phone-photo dataset we
do not have a license for. Those are interesting, and they are not this
three-week plan.
