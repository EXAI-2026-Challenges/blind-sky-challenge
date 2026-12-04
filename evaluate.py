"""Comprehensive evaluation: Multi-Prior LOCO report, test balance & tail diagnostics, 5M param audit, and invariance test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    DEFAULT_CACHE_DIR,
    DEFAULT_DATA_DIR,
    DEFAULT_OUTPUTS_DIR,
    DEFAULT_SUBMISSIONS_DIR,
    DEFAULT_WEIGHTS_DIR,
    KNOWN_CLASSES,
    MAX_INFERENCE_PARAMS,
    RUN_PRESETS,
    UNKNOWN_LABEL,
)
from data import load_test_df
from ood_scoring import estimate_implied_u_k_from_tail
from predict import load_test_images_for_df, predict_from_images, verify_and_load_models


def run_invariance_test(
    run_name: str,
    full_df: pd.DataFrame,
    full_scores: np.ndarray,
    test_images: np.ndarray,
    test_ids: np.ndarray,
    weights_dir: Path,
    sample_n: int = 256,
) -> None:
    """Strictly verify 100% identical predictions under shuffling AND 50% subsetting."""
    rng = np.random.default_rng(123)
    n = min(sample_n, len(test_ids))
    sub_idx = np.sort(rng.choice(len(test_ids), size=n, replace=False))
    shuf_idx = rng.permutation(sub_idx)
    half_idx = shuf_idx[: n // 2]

    # Run on shuffled slice
    df_shuf, sc_shuf, _ = predict_from_images(
        run_name=run_name,
        images_rgb=test_images[shuf_idx],
        ids=test_ids[shuf_idx],
        weights_dir=weights_dir,
        batch_size=32,
        num_workers=2,
    )
    # Run on 50% subset
    df_half, sc_half, _ = predict_from_images(
        run_name=run_name,
        images_rgb=test_images[half_idx],
        ids=test_ids[half_idx],
        weights_dir=weights_dir,
        batch_size=16,
        num_workers=2,
    )

    ref_lbl = dict(zip(full_df["id"].astype(str), full_df["label"].astype(str)))
    ref_sc = dict(zip(full_df["id"].astype(str), full_scores.astype(np.float64)))

    shuf_match = all(ref_lbl[i] == l for i, l in zip(df_shuf["id"], df_shuf["label"]))
    shuf_diffs = np.array([abs(ref_sc[i] - float(s)) for i, s in zip(df_shuf["id"], sc_shuf)], dtype=np.float64)
    half_match = all(ref_lbl[i] == l for i, l in zip(df_half["id"], df_half["label"]))
    half_diffs = np.array([abs(ref_sc[i] - float(s)) for i, s in zip(df_half["id"], sc_half)], dtype=np.float64)

    print("\n=== Strictly Per-Sample Inductive Invariance Audit ===")
    print(f"  Shuffled test (N={len(shuf_idx):4d}) | 100% label match={shuf_match} | med |diff|={np.median(shuf_diffs):.2e} | max |diff|={shuf_diffs.max():.2e}")
    print(f"  50% subset   (N={len(half_idx):4d}) | 100% label match={half_match} | med |diff|={np.median(half_diffs):.2e} | max |diff|={half_diffs.max():.2e}")
    assert shuf_match and half_match, "INDUCTIVE INVARIANCE FAILURE: predictions changed under shuffle/subset!"
    assert float(np.median(shuf_diffs)) < 1e-4 and float(np.median(half_diffs)) < 1e-4, "Median score drift detected!"
    assert float(shuf_diffs.max()) < 1e-2 and float(half_diffs.max()) < 1e-2, "Max score drift detected!"
    print("  >>> INVARIANCE CHECK: PASS (100% strictly inductive)")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate compact OSR run (LOCO report, compliance, invariance, test diagnostics).")
    p.add_argument("--run", type=str, required=True, choices=list(RUN_PRESETS.keys()))
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS_DIR)
    p.add_argument("--outputs-dir", type=Path, default=DEFAULT_OUTPUTS_DIR)
    p.add_argument("--submission-out", type=Path, default=None)
    p.add_argument("--skip-invariance", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_name = args.run
    print(f"==================== EVALUATE: {run_name} ====================")

    # 1. Print Multi-Prior LOCO report if present
    loco_path = args.outputs_dir / run_name / "loco_fusion.json"
    if loco_path.is_file():
        with open(loco_path, encoding="utf-8") as f:
            lc = json.load(f)
        ls = lc["loco_summary"]
        print("\n=== Multi-Prior 5-Fold LOCO Report (3-Block Constrained) ===")
        if lc.get("schema") == "v4_3block":
            print(
                f"  Block weights={lc['block_weights']} | q*={lc['id_quantile']:.3f} | "
                f"AUROC={ls['mean_auroc']:.4f} | Trim U*K={ls['robust_multi_prior_score']:.4f} | "
                f"Med U*K={ls['median_multi_prior_score']:.4f} | Mean U*K={ls['mean_multi_prior_score']:.4f}"
            )
        else:
            print(f"  AUROC={ls['mean_auroc']:.4f} | MultiPrior U*K={ls['best_multi_prior_score']:.4f} | q*={lc['id_quantile']:.3f}")
        print("  Per-Holdout-Class LOCO Breakdown:")
        for fd in lc["folds"]:
            print(
                f"    ood={fd['ood_class']:6s} | closed_acc={fd['closed_acc']:.4f} | AUROC={fd['auroc']:.4f} | "
                f"FPR@95={fd['fpr95']:.4f} | MultiPrior U*K={fd['best_multi_prior_score']:.4f}"
            )
    else:
        print(f"\n[note] No LOCO report found at {loco_path}")

    # 2. Compliance Parameter Audit
    import torch

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, total_params = verify_and_load_models(run_name, args.weights_dir, dev)
    print(f"\n=== Compliance Parameter Cap Audit ===")
    print(f"  Inference neural network params: {total_params:,} / {MAX_INFERENCE_PARAMS:,} (headroom={MAX_INFERENCE_PARAMS - total_params:,}) -> PASS")

    # 3. Run strictly inductive prediction on test set
    test_df = load_test_df(args.data_dir)
    test_ids = np.asarray(test_df["id"].astype(str).tolist(), dtype=str)
    test_images = load_test_images_for_df(test_df, args.data_dir / "test", cache_dir=args.cache_dir)
    sub_df, test_scores, test_preds = predict_from_images(
        run_name=run_name, images_rgb=test_images, ids=test_ids, weights_dir=args.weights_dir
    )

    # Verify against sample_submission.csv
    sample_p = args.data_dir / "sample_submission.csv"
    if sample_p.is_file():
        s_df = pd.read_csv(sample_p)
        assert list(sub_df.columns) == list(s_df.columns), "Column mismatch"
        assert len(sub_df) == len(s_df) and np.array_equal(sub_df["id"].to_numpy(), s_df["id"].astype(str).to_numpy()), "ID order mismatch"

    sub_out = args.submission_out or (DEFAULT_SUBMISSIONS_DIR / f"{run_name}_submission.csv")
    sub_out.parent.mkdir(parents=True, exist_ok=True)
    sub_df.to_csv(sub_out, index=False)

    # 4. Val + Test Balance & Implied U×K Diagnostics
    diag_p = args.outputs_dir / run_name / "full_val_diag.npz"
    if diag_p.is_file():
        with np.load(diag_p) as d:
            val_fused = d["val_fused"]
            val_labels = d["val_labels"]
            tau = float(d["tau"][0])
            id_q = float(d["id_quantile"][0])
            closed_acc = float(d["closed_acc"][0])
            closed_f1 = float(d["closed_f1"][0])
        print(f"\n=== Holdout Closed-Set & Inductive Test Tail Diagnostics ===")
        print(f"  Holdout Val Closed-Set Acc={closed_acc:.4f} | Macro-F1={closed_f1:.4f} | tau={tau:+.4f} @ q={id_q:.3f}")
        for q in (0.50, 0.80, 0.88, 0.90, 0.92, 0.95, 0.99):
            thr = float(np.quantile(val_fused, q))
            frac = float(np.mean(test_scores > thr))
            pi_lb = (frac - (1.0 - q)) / q
            print(f"    val_q{q*100:4.0f} ({thr:+6.2f}): test>thr={frac*100:6.2f}% (N={(test_scores > thr).sum():4d}) | LB unk% >= {pi_lb*100:5.1f}%")
        print(f"\n  Implied U × K sweep across operating quantiles (val-derived tau only):")
        for q_probe in sorted(set([round(id_q, 2), 0.88, 0.90])):
            thr_p = float(np.quantile(val_fused, q_probe))
            e26 = estimate_implied_u_k_from_tail(val_fused, test_scores, q_probe, 0.26, closed_acc=closed_acc)
            e28 = estimate_implied_u_k_from_tail(val_fused, test_scores, q_probe, 0.28, closed_acc=closed_acc)
            e30 = estimate_implied_u_k_from_tail(val_fused, test_scores, q_probe, 0.30, closed_acc=closed_acc)
            is_u = test_scores > thr_p
            bal = " ".join(f"{c}:{int(((test_preds == i) & (~is_u)).sum())}" for i, c in enumerate(KNOWN_CLASSES))
            print(
                f"    q={q_probe:.2f} (tau={thr_p:+.4f}, unk={e28['pred_unk']*100:5.2f}%) | "
                f"U*K(p26/p28/p30)={e26['score']:.4f}/{e28['score']:.4f}/{e30['score']:.4f} | {bal}"
            )
            q_tag = int(round(q_probe * 100))
            p_lbls = [UNKNOWN_LABEL if bool(u) else KNOWN_CLASSES[int(c)] for c, u in zip(test_preds, is_u)]
            q_out = sub_out.parent / f"{run_name}_q{q_tag:02d}.csv"
            pd.DataFrame({"id": test_ids, "label": p_lbls}).to_csv(q_out, index=False)

    print(f"\n=== Predicted Test Class Balance -> {sub_out} (N={len(sub_df)}) ===")
    vc = sub_df["label"].value_counts()
    for lbl in list(KNOWN_CLASSES) + [UNKNOWN_LABEL]:
        cnt = int(vc.get(lbl, 0))
        print(f"  {lbl:8s}: {cnt:4d} ({cnt / len(sub_df) * 100:5.2f}%)")

    # 5. Strictly Per-Sample Inductive Invariance Test
    if not args.skip_invariance:
        run_invariance_test(run_name, sub_df, test_scores, test_images, test_ids, args.weights_dir)


if __name__ == "__main__":
    main()
