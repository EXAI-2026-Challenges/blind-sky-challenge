#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1
PYTHON="${PYTHON:-.venv/bin/python}"; [ -x "$PYTHON" ] || PYTHON=python3
# Strictly test-free, offline. base/teachers/* is a TRAINING-ONLY teacher (never in weights/).
DATA_DIR="${1:-data}"; WEIGHTS_DIR="${2:-weights}"
"$PYTHON" -m v5.train_v5 ft --run ft_s42 --seed 42 --anchor-teacher none --anchor-w 0.0 --data-dir "$DATA_DIR" --weights-dir "$WEIGHTS_DIR"
"$PYTHON" -m v5.train_v5 fdv --run fdv_nano_r16_mix75 --from-run ft_s42 --teacher nano --rank 16 --dw-delta --epochs 20 --bs 96 --mix-p 0.75 --seed 42 --data-dir "$DATA_DIR" --weights-dir "$WEIGHTS_DIR"
