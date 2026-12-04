#!/usr/bin/env bash
set -euo pipefail

# Strictly per-sample inductive, deterministic fp32 inference script (4,056,018 <= 5,000,000 elements).
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export NO_ALBUMENTATIONS_UPDATE=1

PYTHON="${PYTHON:-.venv/bin/python}"
if [ ! -x "$PYTHON" ]; then
  PYTHON="python3"
fi

DATA_DIR="${1:-data}"
OUT_CSV="${2:-submissions/submission.csv}"
WEIGHTS_DIR="${3:-weights}"
RUN_NAME="${RUN_NAME:-zoobot_v1_norm7}"

"$PYTHON" predict.py \
  --run "$RUN_NAME" \
  --data-dir "$DATA_DIR" \
  --weights-dir "$WEIGHTS_DIR" \
  --out "$OUT_CSV"
