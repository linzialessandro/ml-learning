# ml-learning

Using Colab GPU compute on public data: fine-tuning a small vision-language
model to turn handwritten math into LaTeX.

**Goal.** Take a photo or scan of a formula (a blackboard, a notebook page, a
printed book) and get LaTeX back, from a model small enough to run on a
laptop. The training data is public, the code is MIT, and every number in
this README comes from a script in this repository.

**Status.** Phase 1 is done: data pipeline, metrics, training and evaluation
scripts, all tested on CPU, plus a zero-shot baseline on 400 test images.
The prepared dataset is public:
[`linzialessandro/math-ocr-data`](https://huggingface.co/datasets/linzialessandro/math-ocr-data)
(CC BY-NC-SA 4.0, see its card). Session 1 has been run on an L4 (1,236 of
4,000 steps); mid-training metrics (250 images per source) are in
[`results/finetuned_step1236_l4/`](results/finetuned_step1236_l4/) and
[docs/gpu-plan.md](docs/gpu-plan.md). Further sessions are planned there.
The follow-on workstreams (label cleaning, fairer eval, a public leaderboard,
full lines and pages, and a Mac GGUF / HF demo) are in
[docs/roadmap.md](docs/roadmap.md).

## Zero-shot baseline (CPU, 100 test images per source)

| Test set | Qwen3-VL-2B exact | Qwen3-VL-2B CER | Qwen3-VL-2B compile | pix2tex exact | pix2tex CER | Qwen s/img |
|---|---:|---:|---:|---:|---:|---:|
| MathWriting (handwritten, digital ink) | 32% | 0.392 | 99% | 0% | 7.00 | 1.0 |
| CROHME 2019 test (handwritten) | 53% | 0.164 | 99% | 0% | 6.86 | 1.8 |
| CROHME 2023 test (handwritten, incl. scans) | 55% | 0.153 | 99% | 0% | 3.08 | 1.2 |
| IM2LATEX-100K test (printed) | 52% | 0.081 | 100% | 49% | 0.11 | 1.6 |

With 100 images per set, a percentage is good to about ±10 points (95%).
Qwen3-VL-2B already reads handwriting reasonably without any training; most
of its MathWriting errors are look-alike symbols (`\rho`/`p`, `\Delta`/`\triangle`)
and a few runaway outputs (a hundred `$` signs), which a fine-tune should
remove. pix2tex was trained on printed formulas only: on printed input it is
level with Qwen3-VL-2B at 1/80 of the size, and on handwriting it fails, as
expected. The fine-tuning target is the handwriting rows.

*Exact match* is on normalized LaTeX (below). *CER* is the character edit
distance divided by the reference length. *Compile* is the share of
outputs that pdflatex accepts inside `\[ ... \]`. Seconds per image are on
an 8-core Xeon CPU, batch 4. Reproduce with `bash run_baseline.sh` after
`prepare_data.py` (see Quickstart).

## Choices

**Base model: [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct).**

| Model | Params | License | Notes |
|---|---:|---|---|
| **Qwen3-VL-2B-Instruct** | 2.1B | Apache-2.0 | strongest small Qwen VLM; Unsloth vision fine-tuning support (its Qwen3-VL notebook trains on a LaTeX OCR set); official GGUF for llama.cpp |
| Qwen3-VL-4B-Instruct | 4.4B | Apache-2.0 | the step up if 2B plateaus; ~2× the GPU time |
| Qwen2.5-VL-3B-Instruct | 3.8B | Qwen Research (non-commercial) | older and more restrictive than Qwen3-VL-2B |
| Qwen2-VL-2B-Instruct | 2.2B | Apache-2.0 | superseded by Qwen3-VL-2B |
| SmolVLM2-2.2B / SmolVLM-256M | 2.2B / 0.26B | Apache-2.0 | weaker OCR; the 256M one is a possible tiny distillation target later |

Specialist baselines for comparison:
[pix2tex / LaTeX-OCR](https://github.com/lukas-blecher/LaTeX-OCR) (MIT,
~25M params, printed formulas; run here on CPU) and
[TexTeller](https://github.com/OleehyO/TexTeller) (Apache-2.0, ~300M,
printed and handwritten; planned for the GPU eval).

**Data:** MathWriting + CROHME (handwriting, CC BY-NC-SA) and IM2LATEX-100K
(printed, CC0). HME100K, the one set of real phone photos, has no license
and is left out. Details and the reasoning about the model license in
[docs/datasets.md](docs/datasets.md).

**Normalization** ([mathocr/normalize.py](mathocr/normalize.py)). The three
sources write LaTeX differently (`\frac { d } { d t }` against
`\frac{d}{dt}`, `\[...\]` wrappers, `{\bf C}` against `\mathbf{C}`). Before
scoring, both reference and prediction go through the same normalizer,
which removes what a pen cannot show (spacing, `\left`/`\right`, `\mathrm`,
redundant braces) and canonicalizes synonyms, so a correct answer in any
house style counts as correct. Training targets use the normalized form,
so the model learns one convention.

## Layout

```
mathocr/            library: normalize, metrics, data loaders, prompt, remote zip
scripts/
  prepare_data.py   download + normalize + split, dedup train against tests
  predict.py        VLM inference (base or + LoRA adapter), resumable, CPU or GPU
  predict_pix2tex.py  specialist baseline
  evaluate.py       exact match, CER, token edit rate, BLEU-4, compile rate
  train.py          LoRA fine-tune; local checkpoints, resume, deadline stop, fp16 (T4) / bf16 (L4)
  hub_data.py       prepared data to/from a Hub dataset repo (pull is anonymous)
  colab_transfer.py move a checkpoint between a Colab runtime and this machine, no HF token
  mock_colab_server.py, bench_transfer.py  local stand-in for the runtime, and its benchmark
colab/              session.sh (one GPU session), ckpt_pack.py (runtime side of the transfer),
                    watchdog.py (self-unassign backstop)
notebooks/          math_ocr_colab.ipynb (the same steps by hand)
docs/               datasets.md, gpu-plan.md
results/            metrics.json files (predictions are not committed)
tests/              pytest: normalizer, metrics, data round trip, checkpoint transfer
```

## Quickstart (CPU)

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-cpu.txt
pytest -q
# 100 test images per source (a few MB; CROHME is read from Zenodo by HTTP range requests)
python scripts/prepare_data.py --out data/sample --limit 100 --splits test
python scripts/predict.py --data data/sample --out results/zero_shot_qwen3vl2b_cpu --limit 100 --batch-size 4
python scripts/evaluate.py results/zero_shot_qwen3vl2b_cpu
```

The first CROHME read lists the 363k-member archive once (~80 s) and caches
the index under `data/cache/`.

## License

Code: MIT ([LICENSE](LICENSE)). The repository contains no dataset files; the
prepared data is on the Hub (link above) under CC BY-NC-SA 4.0.
Models trained here will carry CC BY-NC-SA 4.0 because of the handwriting
data (see [docs/datasets.md](docs/datasets.md)).
