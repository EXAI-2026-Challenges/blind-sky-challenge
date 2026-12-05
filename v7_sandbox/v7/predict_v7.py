"""v7 strictly per-sample inductive, deterministic fp32 8xD4 predictor (hard-asserts <= 5,000,000 on load)."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
from safetensors import safe_open
from safetensors.torch import load_file
import torch

from config import DEFAULT_CACHE_DIR, DEFAULT_WEIGHTS_DIR, KNOWN_CLASSES, MAX_INFERENCE_PARAMS, UNKNOWN_LABEL
from ood_scoring import smoothed_val_quantile
from v5.branch_net import MultiBranchZoobot
from v7.common_v7 import extract_multibranch_v7, get_device, load_test_bundle_v7
from v7.ood_v7 import V7Fold3Scorer, V7MultiBranchScorer, load_bank_v7


def load_run_v7(run: str, weights_dir: Path, device: torch.device) -> tuple[MultiBranchZoobot, V7MultiBranchScorer | V7Fold3Scorer, dict, int]:
    rd = weights_dir / run
    non_bank = sorted(p for p in rd.glob("*.safetensors") if "bank" not in p.name.lower())
    total = 0
    for p in non_bank:
        with safe_open(str(p), framework="pt") as f:
            for k in f.keys():
                total += int(np.prod(f.get_slice(k).get_shape()))
    if total > MAX_INFERENCE_PARAMS:
        raise RuntimeError(f"COMPLIANCE FAILURE: {rd} non-bank elements {total:,} > {MAX_INFERENCE_PARAMS:,}")
    scorer, meta = load_bank_v7(rd / "train_bank.safetensors")
    mp = rd / meta["model_filename"]
    with safe_open(str(mp), framework="pt") as f:
        mmeta = dict(f.metadata() or {})
    net = MultiBranchZoobot.from_export(load_file(str(mp), device="cpu"), mmeta).to(device).eval()
    return net, scorer, meta, total


def tau_for_v7(meta: dict, fusion: str, q: float | None) -> float:
    if q is None:
        return float(meta["taus"][fusion])
    return smoothed_val_quantile(meta["cal_fusions"][fusion], q)


def predict_arrays_v7(
    net: MultiBranchZoobot, scorer: V7MultiBranchScorer | V7Fold3Scorer, meta: dict,
    images_224: np.ndarray, astro: np.ndarray, device: torch.device, batch_size: int = 64,
    ftd_w: float | None = None,
) -> tuple[dict, dict[str, np.ndarray], np.ndarray]:
    if isinstance(scorer, V7Fold3Scorer):
        branches = [f"fold{k}" for k in range(scorer.n_folds)]
        feats = extract_multibranch_v7(net, images_224, np.arange(len(images_224)), branches, device, batch_size=batch_size)
        preds, blocks = scorer.score_test([feats[b] for b in branches], astro)
        return feats, blocks, preds
    branches = [None] + list(meta["views"])
    feats = extract_multibranch_v7(net, images_224, np.arange(len(images_224)), branches, device, batch_size=batch_size)
    blocks = scorer.blocks(feats, astro)
    preds, _ = scorer.predict_closed(feats, ftd_w=ftd_w)
    return feats, blocks, preds


def to_labels(preds: np.ndarray, scores: np.ndarray, tau: float) -> list[str]:
    return [UNKNOWN_LABEL if float(s) > tau else KNOWN_CLASSES[int(c)] for c, s in zip(preds, scores)]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--fusion", default=None)
    p.add_argument("--q", type=float, default=None)
    p.add_argument("--ftd-w", type=float, default=None)
    p.add_argument("--data-dir", default="auto")
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS_DIR)
    p.add_argument("--out", type=Path, default=Path("submissions/submission.csv"))
    a = p.parse_args()

    t0 = time.perf_counter()
    dev = get_device()
    net, scorer, meta, total = load_run_v7(a.run, a.weights_dir, dev)
    fusion = a.fusion or meta["active_fusion"]
    T = load_test_bundle_v7(a.data_dir, a.cache_dir)
    _, blocks, preds = predict_arrays_v7(net, scorer, meta, T["images_224"], T["astro"], dev, ftd_w=a.ftd_w)
    tau = tau_for_v7(meta, fusion, a.q)
    sub = pd.DataFrame({"id": T["ids"], "label": to_labels(preds, blocks[fusion], tau)})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(a.out, index=False)
    print(f"[predict_v7] {a.run} ({total:,} elems) fusion={fusion} tau={tau:+.4f} -> {a.out} in {time.perf_counter()-t0:.0f}s | {sub['label'].value_counts().to_dict()}", flush=True)


if __name__ == "__main__":
    main()
