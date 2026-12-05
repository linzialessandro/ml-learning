# Colab GPU plan (v1)

Nothing in this file has been run on a GPU yet. Numbers marked *measured*
come from the CPU work in this repository; the rest are estimates that
session 1 replaces with measurements before any long run.

## Inputs

| Item | Value |
|---|---|
| Base model | `Qwen/Qwen3-VL-2B-Instruct` (2.13B params, Apache-2.0); Unsloth mirror `unsloth/Qwen3-VL-2B-Instruct` |
| Method | LoRA r=16 on the language model's attention + MLP projections, bf16 weights (no 4-bit needed on an L4) |
| Training data | ~64k examples: MathWriting 36k, CROHME ~12k, IM2LATEX 16k ([datasets.md](datasets.md)) |
| Steps | 4,000 × batch 16 (8 × 2 accumulation) = 64k examples, 1 epoch |
| Sequence length | *measured* on 100 test images per source with the real processor: mean 134 (MathWriting), 243 (CROHME 2019), 165 (CROHME 2023), 160 (im2latex) tokens including image tokens; answers 20–52 tokens |
| GPU | L4 24 GB (Colab rate read on 2026-12-02: **2.33 CU/h**). T4 fallback at a planning rate of 1.5 CU/h |

## Throughput estimate

Anchors from this account's earlier Colab runs (Qwen3-4B text QLoRA with
Unsloth, batch 8, about 650 tokens per example):

| Run | GPU | s/step | tokens/s |
|---|---|---:|---:|
| 2026-11-24 writing run | L4 | 2.0 (206 steps in 413 s) | ~2,600 |
| 2026-11-28 LaTeX run | T4 | 9.9 (352 steps in 3,499 s) | ~490 |

Scaled to 2.1B parameters (×1.9) that is ~5,000 tokens/s on L4 and ~900 on
T4. An example here is ~170 tokens (*measured*, above), ~220 with padding,
so the naive figure is ~22 examples/s on L4. Short sequences, the vision
tower and image decoding in the data loader all cost extra, so the plan
assumes **8 examples/s on L4** and **2 examples/s on T4**, about a third of
the naive figure.

| | L4 (8 ex/s) | T4 (2 ex/s) |
|---|---:|---:|
| 4,000 steps (64k examples) | ~2.2 h | ~8.9 h |
| CU for training | ~5.2 | ~13.3 |

The L4 is about 2.5× cheaper per example than the T4, so the plan uses the
L4. The L4 has also refused `create_runtime` with FAILED_PRECONDITION on 4
of the last 6 attempts on this account (ledger, Nov 24–29); then the
choice is to retry later or switch to the T4, which is a separate yes.

## Session plan

The Colab MCP login lasts about an hour, so each GPU session is kept under
about 50 minutes and ends with `delete_runtime`. Training runs in the
background inside the runtime (`nohup`), stops itself at `--deadline-ts`,
and pushes `last-checkpoint/` to a private Hub repo every 200 steps; the
next session resumes from there. A kernel-side watchdog
(`colab/watchdog.py`) unassigns the runtime at the session cap even if the
MCP login has lapsed. It is untested on an MCP-created runtime and is
checked in session 1; `delete_runtime` stays the rule either way.

| # | Runtime | What | Wall time | Est. CU | Cap |
|---|---|---|---:|---:|---:|
| 0 | CPU runtime (or the box, 0 CU) | `prepare_data.py` full: download the CROHME zip + HF sets, normalize, dedup against tests, push to a private Hub dataset | ~45 min | ~0.1 | 0.3 |
| 1 | L4 | install (~5 min), pull data, **30-step smoke** (measures s/step and VRAM, tests the Unsloth path and the watchdog), zero-shot base eval on up to 1,000 test images per source, then train to the deadline (~750 steps at 8 ex/s) | 50 min | 1.9 | 2.2 |
| 2–4 | L4 | resume and train (~1,250 steps each at 8 ex/s) | 3 × 50 min | 5.8 | 2.2 each |
| 5 | L4 | fine-tuned eval on the same test images, merge the adapter, push adapter + merged model | 40 min | 1.6 | 1.8 |
| | | **Total** | ~4.5 h GPU | **~9.4** | |

**Recommended cap for the whole math-OCR project: 20 CU.** That covers the
estimate twice over, or the whole plan on a T4 (~15 CU) if the L4 stays
unavailable. Project total before this work: ~6.8 CU, so even at the cap
the project stays under 27 of the 60 CU ceiling.

After session 1, the measured s/step replaces the assumption:

- faster (the naive ~22 ex/s): 4,000 steps take under an hour; the spare
  budget goes to a second epoch or a larger MathWriting share, as a
  separate decision;
- slower (say 4 ex/s): `--max-steps` drops to what fits in ~8 CU of
  training (about 2,800 steps), sessions stay at 50 minutes.

Budget alerts follow the usual rule: at 50% and 80% of each session's
cap, and when the whole project passes 45 CU.

## Alternative: one long background run

Install once, train ~3 h in the background with checkpoints every 200
steps, reconnect the MCP login each hour only to poll `status.json`. It
saves ~4 installs (~0.8 CU) but depends on the watchdog working and on
Alessandro being around for the hourly reconnects. Only after session 1
proves the watchdog.

## After the GPU

- GGUF for llama.cpp / LM Studio on a Mac: `convert_hf_to_gguf.py` on the
  merged model, plus `--mmproj` for the vision tower. Runs on the box
  CPU, 0 CU.
- Compile rate is computed on the box (TeX Live is not on the Colab
  image), from the prediction files pulled back after each eval.

## Secrets

The runtime needs a Hugging Face token with write access to the two
private repos (data: `linzialessandro/math-ocr-data-private`, checkpoints:
`linzialessandro/qwen3vl2b-math-ocr-ckpt`). It is injected as the
environment variable `HF_TOKEN_COLAB` (never echoed). `colab/session.sh`
copies it to `HF_TOKEN`, which is what `huggingface_hub` reads.
