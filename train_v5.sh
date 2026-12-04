#!/usr/bin/env bash
set -euo pipefail
# v5 offline, strictly test-free training: champion FT (pass T) + Foundation-Distilled second View (branch "fdv").
# Requires base/zoobot_efficientnet_b0.safetensors and base/teachers/zoobot_convnext_nano.safetensors (training-only teacher).
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1
PYTHON="${PYTHON:-.venv/bin/python}"; [ -x "$PYTHON" ] || PYTHON=python3
DATA_DIR="${1:-data}"; WEIGHTS_DIR="${2:-weights}"
FT_RUN="${FT_RUN:-ft_s42}"; FDV_RUN="${FDV_RUN:-fdv_nano_r12}"; RANK="${RANK:-12}"
"$PYTHON" -m v5.train_v5 ft  --run "$FT_RUN"  --data-dir "$DATA_DIR" --weights-dir "$WEIGHTS_DIR"
"$PYTHON" -m v5.train_v5 fdv --run "$FDV_RUN" --from-run "$FT_RUN" --teacher nano --rank "$RANK" \
  --data-dir "$DATA_DIR" --weights-dir "$WEIGHTS_DIR"
