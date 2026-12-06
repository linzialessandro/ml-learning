# Datasets and licenses

Checked on 2026-12-05. Nothing in this table is committed to the repository:
every script downloads from the original source at run time.

| Source | What it is | Size | License (primary source) | Used here |
|---|---|---|---|---|
| **MathWriting** (Google, 2024) | Online handwriting (digital pen / touch) of Wikipedia formulas, with a normalized LaTeX label | 230k human + 400k synthetic inks; test 7,644 | **CC BY-NC-SA 4.0** ([paper](https://arxiv.org/abs/2404.10690), [readme](https://github.com/google-research/google-research/tree/master/mathwriting)). Rendered mirror used for loading: [deepcopy/MathWriting-human](https://huggingface.co/datasets/deepcopy/MathWriting-human) (same license, states it) | train / val / test |
| **CROHME 2011–2019** | Handwritten formulas, the standard HMER benchmark; test sets 2014 / 2016 / 2019 | ~10k train | **CC BY-NC-SA 3.0** ([TC11 page](https://tc11.cvc.uab.es/datasets/ICDAR2019-CROHME-TDF_1)) | via the 2023 package |
| **CROHME 2023** | All earlier CROHME data plus new 2023 forms; offline task includes paper scans | 1.8 GB zip; IMG train 22k (10k are OffHME), test 2019 = 1,199, test 2023 = 2,354 | **CC BY-NC-SA 3.0** ([Zenodo 8428035](https://zenodo.org/records/8428035), license field `cc-by-nc-sa-3.0`) | train (CROHME2019 + 2023 forms), val (2016 test + 2023 val), tests 2019 and 2023 |
| **IM2LATEX-100K** (Deng et al., 2016) | Printed formulas rendered from arXiv LaTeX | ~100k (HF export: 67,915 normalized rows) | **CC0 1.0** ([Zenodo 56198](https://zenodo.org/records/56198), [HF export](https://huggingface.co/datasets/yuntian-deng/im2latex-100k)) | train / val / test |
| linxy/LaTeX_OCR | im2latex formulas, plus synthetic handwriting fonts and a CROHME subset | ~100k per config | card says Apache-2.0, but it repackages im2latex (CC0) and CROHME (NC-SA) ([card](https://huggingface.co/datasets/linxy/LaTeX_OCR)) | not used: same content as the two sources above, with a license that understates the CROHME part |
| unsloth/LaTeX_OCR | 1% sample of linxy/LaTeX_OCR, used in the Unsloth vision notebooks | 68k / 7.6k | same caveat ([card](https://huggingface.co/datasets/unsloth/LaTeX_OCR)) | not used |
| OleehyO/latex-formulas | 550k printed arXiv formulas (TexTeller training set) | 2.8 GB | OpenRAIL ([card](https://huggingface.co/datasets/OleehyO/latex-formulas)); arXiv source licenses vary per paper | not used in v1 (printed data is the easy part; an option to scale printed later) |
| HME100K (TAL, 2022) | Camera photos of handwritten formulas from ~10k students | 74,502 train / 24,607 test | **no license stated** ([GitHub](https://github.com/Phymond/HME100K), download via [ai.100tal.com](https://ai.100tal.com/dataset)); HF re-uploads also carry none | **excluded**: the closest data to "phone photo of a notebook", but no grant to redistribute or publish derived weights, and it is children's handwriting |
| Neeze/CROHME-full (HF) | CROHME re-upload | 8.8k train | none stated; labels on the train split look wrong (single symbols on 1366×768 canvases) | not used; the Zenodo package is the primary source |

## What the licenses allow

- **Code** in this repository is MIT. It contains no data.
- **CC0** (im2latex): no conditions.
- **CC BY-NC-SA** (MathWriting 4.0, CROHME 3.0): free for non-commercial use with
  attribution; adaptations must keep the same license. Whether trained
  weights are an "adaptation" of the training images is not settled. The
  conservative reading, which this project follows:
  - the fine-tuned adapter and merged model are published under
    **CC BY-NC-SA 4.0**, non-commercial, with attribution to MathWriting,
    CROHME and IM2LATEX-100K in the model card;
  - the base model (Qwen3-VL-2B-Instruct) is Apache-2.0, which allows this.
- A **permissive-only** variant (im2latex only, CC0) could be published
  under Apache-2.0, but it would not read handwriting. Not planned.
- The prepared training set (images + labels) is published as the public Hub
  dataset [`linzialessandro/math-ocr-data`](https://huggingface.co/datasets/linzialessandro/math-ocr-data)
  under CC BY-NC-SA 4.0 with attribution (see its card, `docs/dataset_card.md`),
  so Colab sessions can pull it with no token.
- CROHME InkML files also contain writer metadata (age, gender, handedness).
  The loaders read only the `truth` LaTeX annotation and the image.

## Recommended mix (v1, ~64k training examples)

| Source | Train examples | Why |
|---|---:|---|
| MathWriting train | 36,000 | largest clean handwriting set, many writers and devices |
| CROHME train (2019 + 2023 forms) | all, ~12,000 | the benchmark domain; paper scans in the 2023 forms |
| IM2LATEX-100K train | 16,000 | keeps printed formulas (book pages, slides) working |

Training records whose normalized formula appears in any test set are
dropped. A photo-like augmentation (rotation, paper tint, blur, JPEG) is
applied to half the training images, since no permissively licensed set
contains camera photos.

## Synthetic multi-formula lines and pages

Because public page-level handwritten math corpora carry incompatible or
missing licenses (see `docs/roadmap.md`), multi-formula line and page examples
are composed synthetically on CPU from the single-formula manifests above
(`mathocr/compose.py` and `scripts/compose_pages.py`):

- **Layout and backgrounds.** Each composed image places 2–6 formulas on a
  white, ruled-paper, noisy, or ruled+noisy canvas with random scale, small
  rotation, and non-overlapping row/column spacing (`--layout page|line|mixed`,
  deterministic with `--seed`).
- **Target LaTeX format.** Formulas are joined in reading order (top-to-bottom
  by row, left-to-right within a row) inside `\begin{gathered} ... \end{gathered}`
  with `\\` separating consecutive formulas (one formula per line). This
  compiles directly inside `\[ ... \]` in `mathocr/metrics.py`, preserves line
  boundaries through `mathocr/normalize.py`, and avoids `&` alignment ambiguity.
- **Manifest and provenance.** Output is written as `pages_<split>.jsonl` plus
  PNGs under `images/<split>/`. Every page record carries `sources`, `licenses`,
  effective `license`, and `items` (each with `id`, `source`, `split`,
  `license`, `latex`, `latex_norm`, `bbox`, and `line`).
- **Split isolation.** Splits are never mixed: `train` pages are composed only
  from `train` examples, `val` only from `val`, and `test` only from `test`.
- **Licenses.** A synthetic page inherits the strictest license of its
  constituent formulas:
  - IM2LATEX-100K only: **CC0 1.0**;
  - CROHME only (or CROHME + IM2LATEX-100K): **CC BY-NC-SA 3.0**;
  - Combined data including MathWriting (MathWriting + CROHME + IM2LATEX-100K):
    **CC BY-NC-SA 4.0** (non-commercial, share-alike, with attribution to the
    original sources).
