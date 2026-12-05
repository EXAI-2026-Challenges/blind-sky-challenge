#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1
PYTHON="${PYTHON:-.venv/bin/python}"; [ -x "$PYTHON" ] || PYTHON=python3
# Strictly per-sample deterministic fp32 8xD4 inference (<= 5,000,000 elements asserted on load).
DATA_DIR="${1:-data}"; OUT_CSV="${2:-submissions/submission.csv}"; WEIGHTS_DIR="${3:-weights}"
"$PYTHON" -m v5.predict_v5 --run fdv_nano_r16_mix75 --fusion S_fdv_core --q 0.92 --data-dir "$DATA_DIR" --weights-dir "$WEIGHTS_DIR" --out "$OUT_CSV"
