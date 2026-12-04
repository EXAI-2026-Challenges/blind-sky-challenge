"""v3_spatial_norm Evaluator: B_norm7 vs B_norm5 diagnostics, q89..q95 sweep (pi=28/30/302), per-class FPR, invariance audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
import torch

from astro_features import extract_astro_batch
from config import (
    DEFAULT_CACHE_DIR,
    DEFAULT_DATA_DIR,
    DEFAULT_OUTPUTS_DIR,
    DEFAULT_SUBMISSIONS_DIR,
    DEFAULT_WEIGHTS_DIR,
    KNOWN_CLASSES,
    MAX_INFERENCE_PARAMS,
    OODConfig,
    UNKNOWN_LABEL,
)
from data import load_test_df
from ood_scoring import (
    NORM7_SIGNALS,
    estimate_implied_u_k_from_tail,
    smoothed_val_quantile,
)
from predict import load_test_images_for_df, predict_from_images, verify_and_load_run


def run_invariance_test(
    run_name: str,
    full_df: pd.DataFrame,
    full_scores: np.ndarray,
    test_images: np.ndarray,
    test_ids: np.ndarray,
    weights_dir: Path,
    sample_n: int = 256,
) -> None:
    rng = np.random.default_rng(123)
    n = min(sample_n, len(test_ids))
    sub_idx = np.sort(rng.choice(len(test_ids), size=n, replace=False))
    shuf_idx = rng.permutation(sub_idx)
    half_idx = shuf_idx[: n // 2]

    df_shuf, sc_shuf, _, _, _ = predict_from_images(
        run_name=run_name, images_rgb=test_images[shuf_idx], ids=test_ids[shuf_idx],
        weights_dir=weights_dir, batch_size=32, num_workers=2,
    )
    df_half, sc_half, _, _, _ = predict_from_images(
        run_name=run_name, images_rgb=test_images[half_idx], ids=test_ids[half_idx],
        weights_dir=weights_dir, batch_size=16, num_workers=2,
    )

    ref_lbl = dict(zip(full_df["id"].astype(str), full_df["label"].astype(str)))
    ref_sc = dict(zip(full_df["id"].astype(str), full_scores.astype(np.float64)))

    shuf_match = all(ref_lbl[i] == l for i, l in zip(df_shuf["id"], df_shuf["label"]))
    shuf_diffs = np.array([abs(ref_sc[i] - float(s)) for i, s in zip(df_shuf["id"], sc_shuf)], dtype=np.float64)
    half_match = all(ref_lbl[i] == l for i, l in zip(df_half["id"], df_half["label"]))
    half_diffs = np.array([abs(ref_sc[i] - float(s)) for i, s in zip(df_half["id"], sc_half)], dtype=np.float64)

    print(f"\n=== Strictly Per-Sample Inductive Invariance Audit ({run_name}) ===")
    print(f"  Shuffled test (N={len(shuf_idx):4d}) | 100% label match={shuf_match} | med |diff|={np.median(shuf_diffs):.2e} | max |diff|={shuf_diffs.max():.2e}")
    print(f"  50% subset   (N={len(half_idx):4d}) | 100% label match={half_match} | med |diff|={np.median(half_diffs):.2e} | max |diff|={half_diffs.max():.2e}")
    assert shuf_match and half_match, "INDUCTIVE INVARIANCE FAILURE!"
    assert float(np.median(shuf_diffs)) < 1e-4 and float(np.median(half_diffs)) < 1e-4, "Median score drift >= 1e-4!"
    print("  >>> INVARIANCE CHECK: PASS (100% strictly inductive)")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate v3_spatial_norm run + invariance audit + q89..q94 CSVs.")
    p.add_argument("--run", type=str, required=True)
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS_DIR)
    p.add_argument("--outputs-dir", type=Path, default=DEFAULT_OUTPUTS_DIR)
    p.add_argument("--submissions-dir", type=Path, default=DEFAULT_SUBMISSIONS_DIR)
    p.add_argument("--export-csvs", action="store_true", help="Write submissions/<run>_q{89,90,91,92,93,94}.csv.")
    p.add_argument("--skip-invariance", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_name = args.run
    ood_cfg = OODConfig()
    print(f"==================== EVALUATE: {run_name} ====================")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, engine, total_elements = verify_and_load_run(run_name, args.weights_dir, dev)
    print(f"\n=== Compliance Parameter Cap Audit ===")
    print(f"  Model: {engine.model_filename} | readout={engine.readout} | T={engine.temperature:.3f}")
    print(f"  Total non-bank .safetensors elements: {total_elements:,} / {MAX_INFERENCE_PARAMS:,} (headroom={MAX_INFERENCE_PARAMS - total_elements:,}) -> PASS")

    test_df = load_test_df(args.data_dir)
    test_ids = np.asarray(test_df["id"].astype(str).tolist(), dtype=str)
    test_images = load_test_images_for_df(test_df, args.data_dir / "test", cache_dir=args.cache_dir)

    te_astro_p = args.cache_dir / "_decoded_images" / "test_astro_40d.npy"
    test_astro = np.load(te_astro_p) if te_astro_p.is_file() else extract_astro_batch(test_images, num_threads=8)

    sub_df, test_scores, test_preds, te_ext, te_blocks = predict_from_images(
        run_name=run_name, images_rgb=test_images, ids=test_ids,
        weights_dir=args.weights_dir, device=dev, astro_override=test_astro,
    )

    sample_p = args.data_dir / "sample_submission.csv"
    if sample_p.is_file():
        s_df = pd.read_csv(sample_p)
        assert list(sub_df.columns) == list(s_df.columns)
        assert len(sub_df) == len(s_df) and np.array_equal(sub_df["id"].to_numpy(), s_df["id"].astype(str).to_numpy())

    cache_p = args.outputs_dir / run_name / "analysis_cache_fp32.npz"
    with np.load(cache_p) as d:
        cdata = {k: d[k] for k in d.files}
    cdata["te_f"] = te_ext["emb_final"]
    cdata["te_c"] = te_ext["emb_ctr"]
    cdata["te_d"] = te_ext["emb_diff"]
    cdata["te_lg"] = te_ext["logits"]
    cdata["te_a"] = test_astro
    np.savez(cache_p, **cdata)

    va_ext = {"emb_final": cdata["va_f"], "emb_ctr": cdata["va_c"], "emb_diff": cdata["va_d"], "logits": cdata["va_lg"]}
    va_y, va_a = cdata["va_y"], cdata["va_a"]
    va_preds, val_scores, va_cal, va_blocks = engine.score_batch(va_ext, va_a)
    _, _, te_cal, _ = engine.score_batch(te_ext, test_astro)

    va_acc = float(np.mean(va_preds == va_y))
    va_f1 = float(f1_score(va_y, va_preds, average="macro", zero_division=0))

    print(f"\n=== Holdout Closed-Set Val Accuracy & Confusion Matrix (N_val={len(va_y)}) ===")
    print(f"  val_acc={va_acc:.4f} | val_f1={va_f1:.4f} | T={engine.temperature:.3f}")
    cm = confusion_matrix(va_y, va_preds, labels=list(range(len(KNOWN_CLASSES))))
    print("            " + " ".join(f"{c:>7s}" for c in KNOWN_CLASSES))
    for i, c in enumerate(KNOWN_CLASSES):
        print(f"    {c:8s}" + " ".join(f"{cm[i, j]:7d}" for j in range(len(KNOWN_CLASSES))))

    print(f"\n=== Per-Signal & Block Tail Separation ({run_name}) ===")
    print(f"  {'Signal / Block':20s} | {'pi@50':>6s} | {'pi@90':>6s} | {'pi@92':>6s} | {'pi@94':>6s} | {'pi@95':>6s} | {'UK90(302)':>9s} | {'UK92(302)':>9s} | {'UK94(302)':>9s} | {'UK95(302)':>9s}")
    print("  " + "-" * 112)

    def _row(label: str, v_arr: np.ndarray, t_arr: np.ndarray) -> dict[str, float]:
        pis = {q: (float(np.mean(t_arr > smoothed_val_quantile(v_arr, q))) - (1 - q)) / q * 100 for q in (0.50, 0.90, 0.92, 0.94, 0.95)}
        u90 = estimate_implied_u_k_from_tail(v_arr, t_arr, 0.90, 0.302, va_acc)["score"]
        u92 = estimate_implied_u_k_from_tail(v_arr, t_arr, 0.92, 0.302, va_acc)["score"]
        u94 = estimate_implied_u_k_from_tail(v_arr, t_arr, 0.94, 0.302, va_acc)["score"]
        u95 = estimate_implied_u_k_from_tail(v_arr, t_arr, 0.95, 0.302, va_acc)["score"]
        print(
            f"  {label:20s} | {pis[0.50]:5.1f}% | {pis[0.90]:5.1f}% | {pis[0.92]:5.1f}% | {pis[0.94]:5.1f}% | {pis[0.95]:5.1f}% | "
            f"{u90:9.4f} | {u92:9.4f} | {u94:9.4f} | {u95:9.4f}"
        )
        return pis

    for s in NORM7_SIGNALS:
        _row(s, va_cal[s], te_cal[s])
    _row("B_norm5 (ref)", va_blocks["B_norm5"], te_blocks["B_norm5"])
    _row("B_norm7", va_blocks["B_norm7"], te_blocks["B_norm7"])
    _row("B_astro", va_blocks["B_astro"], te_blocks["B_astro"])
    print("  " + "-" * 112)
    _row("FUSED_norm5 (ref)", va_blocks["FUSED_norm5"], te_blocks["FUSED_norm5"])
    fused_pis = _row(f"FUSED_norm7 [{run_name}]", val_scores, test_scores)

    print(f"\n=== Smoothed-Quantile Sweep & Class Balance ({run_name}) ===")
    q_summary = {}
    for q in ood_cfg.q_sweep:
        thr = smoothed_val_quantile(val_scores, q)
        is_u = test_scores > thr
        e28 = estimate_implied_u_k_from_tail(val_scores, test_scores, q, 0.28, va_acc)["score"]
        e30 = estimate_implied_u_k_from_tail(val_scores, test_scores, q, 0.30, va_acc)["score"]
        e302 = estimate_implied_u_k_from_tail(val_scores, test_scores, q, 0.302, va_acc)["score"]
        lbls = [UNKNOWN_LABEL if bool(u) else KNOWN_CLASSES[int(c)] for c, u in zip(test_preds, is_u)]
        vc = pd.Series(lbls).value_counts()
        bal = {c: int(vc.get(c, 0)) for c in list(KNOWN_CLASSES) + [UNKNOWN_LABEL]}
        bal_s = " ".join(f"{c}:{bal[c]:3d}" for c in KNOWN_CLASSES)
        vfprs = [float(np.mean(val_scores[va_y == ci] > thr)) * 100.0 for ci in range(len(KNOWN_CLASSES))]
        fpr_s = "/".join(f"{x:.1f}" for x in vfprs)
        print(
            f"  q={q:.2f} (tau={thr:+.4f}, unk={is_u.mean()*100:5.2f}% [{bal['unknown']:4d}]) | "
            f"UK(28/30/302)={e28:.4f}/{e30:.4f}/{e302:.4f} | {bal_s} | val_FPR%({fpr_s})"
        )
        q_summary[f"q{int(round(q*100))}"] = {
            "tau": thr, "unk": float(is_u.mean() * 100),
            "p28": e28, "p30": e30, "p302": e302, "bal": bal, "val_fpr": vfprs,
        }
        if args.export_csvs and q in ood_cfg.export_qs:
            args.submissions_dir.mkdir(parents=True, exist_ok=True)
            out_p = args.submissions_dir / f"{run_name}_q{int(round(q*100)):02d}.csv"
            pd.DataFrame({"id": test_ids, "label": lbls}).to_csv(out_p, index=False)

    summary_p = args.outputs_dir / run_name / "eval_summary.json"
    summary_p.write_text(
        json.dumps(
            {
                "run_name": run_name,
                "readout": engine.readout,
                "total_elements": total_elements,
                "val_acc": va_acc,
                "val_f1": va_f1,
                "pis": {str(k): v for k, v in fused_pis.items()},
                "q": q_summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if not args.skip_invariance:
        run_invariance_test(run_name, sub_df, test_scores, test_images, test_ids, args.weights_dir)


if __name__ == "__main__":
    main()
