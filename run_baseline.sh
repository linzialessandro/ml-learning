#!/bin/bash
# CPU zero-shot baselines on 100 test images per source. Resumable.
cd "$(dirname "$0")"
. .venv/bin/activate
python scripts/predict.py --data data/sample --out results/zero_shot_qwen3vl2b_cpu \
  --model Qwen/Qwen3-VL-2B-Instruct --limit 100 --batch-size 4 --threads 8 && echo QWEN_DONE
deactivate
. .venv-p2t/bin/activate   # separate env: pip install pix2tex
python scripts/predict_pix2tex.py --data data/sample --out results/zero_shot_pix2tex_cpu --limit 100 && echo P2T_DONE
deactivate
. .venv/bin/activate
python scripts/evaluate.py results/zero_shot_qwen3vl2b_cpu > results/zero_shot_qwen3vl2b_cpu/table.md
python scripts/evaluate.py results/zero_shot_pix2tex_cpu > results/zero_shot_pix2tex_cpu/table.md
echo BASELINE_DONE
