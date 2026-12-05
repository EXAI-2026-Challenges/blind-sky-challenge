#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1
PYTHON="${PYTHON:-.venv/bin/python}"; [ -x "$PYTHON" ] || PYTHON=python3
DATA_DIR="${1:-data}"; OUT_CSV="${2:-submissions/submission.csv}"; WEIGHTS_DIR="${3:-weights}"
"$PYTHON" -m v7.predict_v7 --run v7_dual_r8_base --fusion S_v7_rich --q 0.92 --data-dir "$DATA_DIR" --weights-dir "$WEIGHTS_DIR" --out "$OUT_CSV"
