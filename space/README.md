---
title: Math OCR (Qwen3-VL-2B)
emoji: 📐
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.23.0
app_file: app.py
suggested_hardware: zero-a10g
license: cc-by-nc-sa-4.0
---

# Math OCR (Qwen3-VL-2B)

Turn an uploaded or hand-drawn image of a mathematical formula into LaTeX,
with a live rendered preview.

## Configuration

Set the following Space environment variables to point the app at a fine-tuned
LoRA adapter:

- `BASE_MODEL_ID` (optional, default: `Qwen/Qwen3-VL-2B-Instruct`)
- `ADAPTER_REPO_ID` (optional, Hugging Face repo ID of the LoRA adapter; if
  unset, the base model runs zero-shot)

The inference handler uses `@spaces.GPU` (with a guarded `import spaces`
fallback) so the Space runs on Hugging Face ZeroGPU as well as standard GPU or
CPU runtimes.

## License and attribution

- Space and fine-tuned weights: **CC BY-NC-SA 4.0** (non-commercial,
  share-alike).
- Base model: `Qwen/Qwen3-VL-2B-Instruct` (Apache-2.0).
- Training data sources: MathWriting (CC BY-NC-SA 4.0), CROHME (CC BY-NC-SA
  3.0), and IM2LATEX-100K (CC0 1.0).
