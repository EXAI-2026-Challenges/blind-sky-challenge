#!/usr/bin/env bash
set -euo pipefail

# Offline-reproducible, strictly test-free training script (<= 5,000,000 inference elements).
# Loads base weights strictly from base/zoobot_efficientnet_b0.safetensors (zero internet required).
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export NO_ALBUMENTATIONS_UPDATE=1

PYTHON="${PYTHON:-.venv/bin/python}"
if [ ! -x "$PYTHON" ]; then
  PYTHON="python3"
fi

DATA_DIR="${1:-data}"
WEIGHTS_DIR="${2:-weights}"

"$PYTHON" train.py \
  --run zoobot_final \
  --data-dir "$DATA_DIR" \
  --weights-dir "$WEIGHTS_DIR"
