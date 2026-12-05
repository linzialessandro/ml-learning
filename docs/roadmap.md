# Roadmap (Dec 2026)

Checked on 2026-12-05. This is a plan, not a run log. Nothing in this
document spends Colab CU or Gemini credits; each workstream below that
would spend either needs a separate yes before the first call or runtime.

v1 training (Qwen3-VL-2B-Instruct LoRA on
[linzialessandro/math-ocr-data](https://huggingface.co/datasets/linzialessandro/math-ocr-data))
is already approved at 20 CU and runs in parallel. These five workstreams
sit alongside that training, not instead of it.

## Order and two-to-three-week timeline

About 1–2 hours on a weekday, 3–4 hours across a weekend. Dates assume
work starts the week of 2026-12-07.

| When | What | Why this order |
|---|---|---|
| Week 1 | **2. Fairer eval** (render check first, no Gemini required). Then a **1. label-cleaning pilot** of 500 stratified train images | Honest scores should be ready for the remaining GPU sessions. The same Gemini I/O helper serves cleaning and the judge |
| Week 1–2 | Finish v1 training; score the fine-tune with the new metrics | Current labels stay until a cleaned manifest exists |
| Week 2 | **3. Public leaderboard** on a fixed held-out subset (1,000 images per source, or 500 if time is tight) | Same protocol, five systems, one table in `results/` |
| Week 2–3 | **5. GGUF** of the merged model on the box (0 CU). Prove the mmproj path on the official base GGUF first | Conversion does not need a published repo |
| Week 2–3 | **4. Lines and pages**: license survey + synthetic multi-line pages from data we already have. No Gemini pseudo-labels | Real page training is a new CU decision, after v1 numbers exist |
| Only after a yes | Public model upload, HF Space demo, any pass that would spend more than the Gemini cap below, page-level Colab training | See [What needs a yes](#what-needs-a-yes) |

## Budget

### Colab CU

Rates used here: T4 1.5 CU/h (planning), L4 2.33 CU/h (read 2026-12-02).
Monthly allowance: 200 CU. Already used on earlier work: about 6.8 CU.
Current approval for v1 math-OCR training: 20 CU.

| Workstream | Colab CU | Notes |
|---|---:|---|
| 1. Label cleaning | 0 | Box / CPU only |
| 2. Fairer eval | 0, optionally 0.5–1.5 | Metric code is CPU. Re-running model inference can ride a planned training session or use a short T4 |
| 3. Leaderboard | 0–2 | pix2tex and base Qwen already have 100-image CPU numbers; TexTeller and the fine-tune may need a short T4. Stay inside the 20 CU cap if folded into a training session; a dedicated eval runtime needs a yes |
| 4. Lines and pages (research + synthetic data) | 0 | Box / CPU |
| 4. Lines and pages (optional later training) | 8–12 on T4 (estimate) | **Outside** the 20 CU training approval; separate yes |
| 5. Mac GGUF and HF demo | 0 | Box CPU + Hugging Face; no Colab |

v1 training (already approved) plus workstreams 1–3 and 5 is at most about
22 CU, plus the 6.8 CU already spent, still under 15% of the 200 CU month
and under the old 45 / 60 CU project alerts. Page-level training would add
about 8–12 CU and needs its own yes. Alerts stay as in
[gpu-plan.md](gpu-plan.md): 50% and 80% of each session cap, and when the
project passes 45 CU.

### Gemini API credits

Source: [Gemini Developer API pricing](https://ai.google.dev/gemini-api/docs/pricing)
and [token counting](https://ai.google.dev/gemini-api/docs/tokens), fetched
2026-12-05. Images are billed as input tokens: an image ≤384 px in both
dimensions is 258 tokens; larger images are split into 768×768 tiles at 258
tokens each. Output pricing includes thinking tokens. The Batch API is
listed as a 50% reduction on the paid tier; the estimates below use
**standard** paid rates (no batch discount).

Paid-tier rates used here (USD per 1M tokens):

| Model | ID | Input | Output (incl. thinking) |
|---|---|---:|---:|
| Gemini 3.1 Flash-Lite | `gemini-3.1-flash-lite` | $0.25 (text / image / video) | $1.50 |
| Gemini 3.5 Flash-Lite | `gemini-3.5-flash-lite` | $0.30 | $2.50 |
| Gemini 3.8 Flash | `gemini-3.8-flash` | $0.75 through 2026-12-31; $1.50 from 2027-01-01 | $3.75 through 2026-12-31; $7.50 from 2027-01-01 |

Planning assumption for a **formula crop**: 258 image tokens (one tile) +
350 text tokens (prompt and the current label) = 608 input tokens;
200 output tokens with thinking turned **off**. If a source is systematically
larger than one tile, or if thinking is left on, the dollar figures scale
linearly. Calibrate on the first 10 paid calls with `count_tokens` / response
`usage` and revise before any larger pass. **Do not invent a lower number
from Qwen image-token counts**; those are a different tokenizer.

Cost per formula-crop call under that assumption:

| Model | Per image | 500 images | 2,000 images | 63,700 images (full train) |
|---|---:|---:|---:|---:|
| `gemini-3.1-flash-lite` | $0.000452 | $0.23 | $0.90 | $28.79 |
| `gemini-3.5-flash-lite` | $0.000682 | $0.34 | $1.37 | $43.47 |
| `gemini-3.8-flash` (2026 rate) | $0.001206 | $0.60 | $2.41 | $76.82 |

A full pass over the 63,700 training images does not fit in $10, even on
the cheapest Flash-Lite model. Thinking must stay off for volume work: 2,000
thinking tokens on `gemini-3.8-flash` raise the 2026 rate to about $0.0087
per image ($4.35 for 500, $17.41 for 2,000).

Planned Gemini spend (inside ~$10 of AI Studio credits), defaulting to
`gemini-3.1-flash-lite` for volume and a small `gemini-3.8-flash` sample
for hard cases:

| Item | Calls (plan) | Estimate |
|---|---:|---:|
| Cleaning pilot, 500 stratified train images | 500 | $0.23–$0.60 |
| Optional expanded cleaning, only if the pilot finds real noise, hard cap | ≤2,000 more | $0.90–$2.41 |
| Eval judge, only on render/exact disagreements, ~25% of 4,000 images | ~1,000 | $0.45–$1.21 |
| Leaderboard: Gemini as a system, 1,000 images × 4 sources (prompt only, ~120 output tokens) | 4,000 | $1.18–$3.17 |
| **Planned total** | | **about $3–$7** |
| Headroom until $10 | | leave at least $3 |

Rules:

- Warn at **$5** (50%) and **$8** (80%) of the $10 credits. Stop at $10.
  Nothing is spent beyond the credits without a yes.
- Confirm the remaining credit balance in AI Studio before the first call.
  Access the API through a Cloud project with an active billing account so
  the calls are [Paid Services](https://ai.google.dev/gemini-api/docs/terms)
  (effective 2026-03-23). On unpaid quota, Google may use prompts and
  responses to improve its products. (In the EEA the paid data-use terms
  also apply to unpaid quota, but a public demo that calls Gemini still
  requires Paid Services.)
- No free-tier reliance for this project, no Grounding with Google Search
  (extra per-query fees), no spending in this planning PR.

A `GEMINI_API_KEY` environment variable is present on the box (checked
2026-12-05, value not printed). `GOOGLE_API_KEY` is not set. This document
makes no API calls.

## 1. Gemini label cleaning

**Goal.** Estimate how often a training label does not match the image, and
produce a cleaned-split manifest that drops or flags those rows. Never
overwrite the original dataset.

**Method.** Stratified sample of 500 training images (across MathWriting,
CROHME, IM2LATEX, and the photo-like augmentation flag). Send image +
current normalized label to `gemini-3.1-flash-lite` with thinking off, and
ask for a structured verdict (`match` / `mismatch` / `uncertain`, short
reason, optional suggested LaTeX). Spot-check 50 verdicts by hand, including
every mismatch. Report a noise rate with a confidence interval per source
before any larger pass. If the noise rate is high enough to matter (say
above about 3–5% on a source), a second pass of up to 2,000 further images
is allowed under the dollar cap above; a full 63,700-image pass is not.

Replacement labels from Gemini are **not** written into training targets.
See the terms note in workstream 4. The manifest may only drop or flag a
row, or keep the original label.

**Deliverable.** `data/manifests/train-cleaned-v1.jsonl` (or the same on
the Hub dataset as a new config), listing `id`, source, verdict, and
action (`keep` / `drop` / `flag`). Original parquet/rows stay intact. A
short note in `results/label_cleaning/` with the noise rates.

**Success metric.** Pilot finished for ≤$0.60; at least 50 human-reviewed
verdicts; a per-source noise rate. A cleaned training run is a later
decision, not part of the pilot.

**Cost.** 0 CU. Gemini $0.23–$0.60 for the pilot; up to about $2.40 more
if an expanded pass is approved after the numbers.

**Dependencies.** Public train split; Gemini key and a yes to spend
credits; a small `scripts/gemini_label_check.py` (new).

**Needs a yes.** First paid Gemini call; any pass beyond the 500-image
pilot; using Gemini text as a new training label (not recommended).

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

Send only the disagreement and unresolved cases to a Gemini judge
(`gemini-3.1-flash-lite`, thinking off; a 100-case `gemini-3.8-flash`
overlap to measure judge agreement). The judge sees the image plus both
LaTeX strings and answers equivalent / not / uncertain. It does not see
which string is the reference.

**Deliverable.** `render_match` and `judge_match` columns in
`scripts/evaluate.py`, plus a short report: exact match, render-equivalent
rate, judge-equivalent rate, and the gap (how many exact-match failures
the render check recovers).

**Success metric.** On the same 100-per-source zero-shot predictions already
in `results/`, a published gap number, e.g. "exact 32%, render-equivalent
48% on MathWriting." The new metric is reproducible without Gemini; the
judge is an add-on.

**Cost.** 0 CU for the metric. Gemini about $0.45–$1.21 if we judge ~1,000
disagreements from a 4,000-image eval. pdflatex stays on the box (TeX Live
is not on the Colab image).

**Dependencies.** TeX Live on the box (already used for compile rate).
Gemini only for the judge layer.

**Needs a yes.** The Gemini judge calls (the render check itself does not).

## 3. Public leaderboard

**Goal.** One table, one held-out protocol, five systems, so a reader can
compare them without trusting a blog number.

**Method.** Fixed test lists committed as ID files (1,000 images per source
if CPU/GPU time allows; otherwise 500, which is already much tighter than
the current ±10 points on 100 images). Metrics from workstream 2. Systems:

1. Our fine-tuned Qwen3-VL-2B LoRA (after v1 training);
2. Base `Qwen/Qwen3-VL-2B-Instruct` (100-image CPU numbers already exist;
   rerun on the larger list);
3. pix2tex / LaTeX-OCR (same);
4. [TexTeller](https://github.com/OleehyO/TexTeller) (planned already in
   the README; run once, cache predictions);
5. Gemini (`gemini-3.1-flash-lite` as the cheap row, plus an optional 200-image
   `gemini-3.8-flash` subsample). Prompt only, thinking off, same
   normalization as everyone else.

**Deliverable.** `results/leaderboard/table.md` in this repo (exact,
render-equivalent, CER, compile rate, seconds per image, date, model id).
Predictions stay uncommitted if they are bulky; metrics and IDs are enough
to reproduce. An HF dataset or Space for the table is optional and later.

**Success metric.** All five rows filled on the same IDs. Gemini and
TexTeller may be marked "subset" if the 4,000-image budget is tight, but
the IDs must be a prefix of the full list.

**Cost.** 0–2 CU if TexTeller or the fine-tune eval needs a short T4;
otherwise CPU. Gemini $1.18–$3.17 for 4,000 Flash-Lite transcriptions
($5.28 for the full 17,930-image test, which we should not do on the first
pass).

**Dependencies.** Workstream 2 metrics; v1 checkpoint for our row; TexTeller
weights; a yes for the Gemini row.

**Needs a yes.** Gemini as a listed system (paid calls); a dedicated GPU
runtime if it is not folded into an approved training session.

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
   pseudo-labels would also be expensive (4–9 tiles per page) and would
   not fit the $10 cap at any useful scale.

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

**Needs a yes.** Any new dataset not in [datasets.md](datasets.md); any
Gemini use for training labels; any Colab session for page training
(CU cap announced first, as usual).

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
llama.cpp revision, sha256, a 20-image HF-vs-GGUF CER). Local GGUF on
the box or in a private Hub repo until a public-upload yes. Space code
can live in-tree and stay unpublished.

**Success metric.** Official base GGUF runs on the Mac; fine-tune GGUF
matches HF on the 20-image check; Q4_K_M fits comfortably in laptop RAM
(2B class, plus mmproj).

**Cost.** 0 CU, $0 Gemini. Disk is the real constraint: write under a
workspace folder that is not a cache/build name, and delete converted
FP16 copies once the quant is checked.

**Dependencies.** Merged HF checkpoint from v1; recent llama.cpp; a Mac
for the final Metal check (the box can convert and smoke-test on CPU).

**Needs a yes.** Publishing the merged model, the GGUF, or a Space.
A published handwriting model is **CC BY-NC-SA 4.0** with attribution to
MathWriting, CROHME, and IM2LATEX-100K ([datasets.md](datasets.md)).

## What needs a yes

Collected from the five workstreams. Until then, the work that can proceed
is: render-check code, synthetic page composition, GGUF conversion
experiments on the official base model, and documentation.

| Decision | Default in this plan |
|---|---|
| Spend any Gemini credits (first call) | Wait for a yes. Proposed first spend: workstream 1 pilot, cap $0.60 |
| Paid billing project, not unpaid quota | Recommended yes |
| Expanded cleaning beyond 500 images | Only after the pilot noise rate, cap stated in advance |
| Write Gemini-generated LaTeX into training targets | No |
| Gemini as an eval judge, and Gemini as a leaderboard row | Wait for a yes; combined planned cost is inside the $3–$7 envelope |
| Public upload of the model, GGUF, or a Space | Wait for a separate yes; license would be CC BY-NC-SA 4.0 |
| Any Colab session not already in the 20 CU v1 plan, including page training (~8–12 CU) or a dedicated leaderboard GPU | Announce GPU and CU cap, wait for a yes |
| Any dataset not already listed as used in [datasets.md](datasets.md) | Wait for a yes. HME100K, M²E, and UniMER-as-a-whole are out |
| Spend past $10 credits or past the 20 CU v1 cap | Always a separate yes |

## Out of scope until the above is done

A 4B upgrade, distillation to SmolVLM-256M, and a phone-photo dataset we
do not have a license for. Those are interesting, and they are not this
three-week plan.
