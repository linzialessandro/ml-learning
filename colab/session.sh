#!/bin/bash
# One Colab GPU session: install, pull the private data, train in the
# background until DEADLINE_TS, checkpointing to the private Hub repo.
# Usage (from a Colab cell or the Colab MCP):
#   # token is injected as HF_TOKEN_COLAB (or export HF_TOKEN=...); never echo it
#   # DATA_REPO / CKPT_REPO default to the private repos under linzialessandro
#   export DEADLINE_TS=$(( $(date +%s) + 45*60 ))
#   bash colab/session.sh train     # or: smoke | eval
set -euo pipefail
# Colab injects a write token as HF_TOKEN_COLAB; huggingface_hub reads HF_TOKEN.
# Never echo either variable.
if [ -n "${HF_TOKEN_COLAB:-}" ]; then
  export HF_TOKEN="$HF_TOKEN_COLAB"
fi
: "${DATA_REPO:=linzialessandro/math-ocr-data-private}"
: "${CKPT_REPO:=linzialessandro/qwen3vl2b-math-ocr-ckpt}"
MODE=${1:-train}
cd /content
[ -d ml-learning ] || git clone -q https://github.com/linzialessandro/ml-learning
cd ml-learning
pip install -q -r requirements-gpu.txt > /content/pip.log 2>&1
python scripts/hub_data.py pull --dir /content/data --repo "$DATA_REPO"
COMMON="--data /content/data --out /content/ckpt --hub-repo $CKPT_REPO --deadline-ts $DEADLINE_TS --unsloth"
MIX="--mix mathwriting=36000 crohme2019=all im2latex=16000"
case "$MODE" in
  smoke)  # 30 steps: measures s/step and VRAM, writes /content/ckpt/train_metrics.json
    python scripts/train.py $COMMON $MIX --out /content/ckpt-smoke --hub-repo "" --max-steps 30 \
      --save-steps 1000 --eval-steps 1000 > /content/train.log 2>&1 ;;
  train)
    nohup python scripts/train.py $COMMON $MIX --max-steps ${MAX_STEPS:-4000} --save-steps 200 \
      --eval-steps 1000 > /content/train.log 2>&1 &
    echo "TRAIN_STARTED pid $!" ;;
  eval)
    ADAPTER=${ADAPTER:-}
    nohup python scripts/predict.py --data /content/data --out /content/pred \
      --limit ${EVAL_LIMIT:-1000} --batch-size 32 ${ADAPTER:+--adapter $ADAPTER} > /content/eval.log 2>&1 &
    echo "EVAL_STARTED pid $!" ;;
esac
