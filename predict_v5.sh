#!/usr/bin/env bash
set -euo pipefail
# v5 strictly per-sample deterministic fp32 inference (<= 5,000,000 elements hard-asserted on load).
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1
PYTHON="${PYTHON:-.venv/bin/python}"; [ -x "$PYTHON" ] || PYTHON=python3
DATA_DIR="${1:-data}"; OUT_CSV="${2:-submissions/submission.csv}"; WEIGHTS_DIR="${3:-weights}"
RUN_NAME="${RUN_NAME:-fdv_nano_r12}"; FUSION="${FUSION:-S_fdv_core}"; Q="${Q:-0.92}"
"$PYTHON" -m v5.predict_v5 --run "$RUN_NAME" --fusion "$FUSION" --q "$Q" \
  --data-dir "$DATA_DIR" --weights-dir "$WEIGHTS_DIR" --out "$OUT_CSV"
