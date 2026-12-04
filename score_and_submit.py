"""Stage 2 CLI (v3): Pure-geometry OOD scoring, multi-backbone LOCO fusion, and submission writer.

Strictly inductive: ALL calibrators, temperatures, covariances, subspaces, and rejection thresholds
are fit exclusively on train/val (or OOF) splits and NEVER on test/.

Examples:
  # Step 0: Fast v2 fixed submissions from cache/v2_fast_rgb
  python score_and_submit.py --mode submit --run-dir cache/v2_fast_rgb \
      --model-weights dinov2_reg4=0.50 convnextv2_tiny=0.25 siglip_256=0.25 \
      --id-quantiles 0.88 0.90 0.92 --out-prefix submissions/v2_fixed

  # v3 LOCO calibration (fine-tuned + frozen giants)
  python score_and_submit.py --mode loco --run-dir cache/v3_loco --frozen-dir cache/v3/frozen \
      --save-fusion cache/v3/fusion_config.json

  # v3 Final 5-fold ensemble submission + sensitivity sweep + buffer-only benchmark
  python score_and_submit.py --mode submit --run-dir cache/v3 --frozen-dir cache/v3/frozen \
      --fusion-config cache/v3/fusion_config.json --out submissions/v3_ensemble_opt.csv
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from osr.config import CLASS_TO_IDX, DEFAULT_DATA_DIR, DEFAULT_SUBMISSIONS_DIR, KNOWN_CLASSES, UNKNOWN_LABEL
from osr.data import build_holdout_split, build_kfold_splits, build_loco_splits, load_train_df
from osr.metrics import (
    compute_weighted_u_k_at_prior,
    estimate_implied_u_k_from_tail,
    evaluate_loco_fold,
    make_calibrator,
    optimize_fusion_weights_on_loco,
)
from osr.ood import (
    BUFFER_ONLY_SIGNALS,
    SIGNAL_NAMES,
    BackboneOODDetector,
    cross_model_disagreement,
    run_ood_sign_assertions,
    softmax_np,
)

# Pure-geometry default weights (RMDS & weak logit/TTA signals intentionally excluded)
DEFAULT_GEOM_SIGNAL_WEIGHTS: dict[str, float] = {
    "maha": 0.30,
    "maha_l2": 0.20,
    "maha_pcc": 0.15,
    "vim_resid": 0.20,
    "knn": 0.15,
}
DEFAULT_V3_SIGNAL_WEIGHTS: dict[str, float] = {
    "maha": 0.22,
    "maha_l2": 0.16,
    "maha_pcc": 0.12,
    "vim_resid": 0.16,
    "knn_multi": 0.12,
    "mid_maha": 0.12,
    "mid_knn": 0.05,
    "fdbd": 0.05,
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 2 (v3): Pure-geometry OOD scoring, LOCO calibration, and submission.")
    p.add_argument("--mode", choices=["loco", "submit"], required=True)
    p.add_argument("--run-dir", type=Path, required=True, help="Stage 1 run cache directory.")
    p.add_argument("--frozen-dir", type=Path, default=None, help="Optional directory containing frozen giant caches.")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Dataset dir (needed for frozen split indexing).")
    p.add_argument("--models", nargs="*", default=None, help="Subset of fine-tuned model subdirs to include.")
    p.add_argument("--frozen-models", nargs="*", default=None, help="Subset of frozen model subdirs to include.")
    p.add_argument(
        "--model-weights",
        nargs="*",
        default=None,
        help="Optional per-model weights as name=weight (e.g. dinov2_reg4=0.50 convnextv2_tiny=0.25 siglip_256=0.25).",
    )
    p.add_argument("--knn-k", type=int, default=20)
    p.add_argument(
        "--cal-mode",
        choices=["rank_probit_tail", "log_robust", "global_robust", "per_class"],
        default="rank_probit_tail",
        help="Global outlier-proof calibrator (default: rank_probit_tail; NO PerClassCalibrator).",
    )
    p.add_argument("--priors", type=float, nargs="+", default=[0.22, 0.28, 0.33, 0.38])
    p.add_argument("--l2-reg", type=float, default=0.015, help="L2 regularization toward uniform weights in LOCO.")
    p.add_argument("--fusion-config", type=Path, default=None, help="JSON with learned fusion weights & id_quantile.")
    p.add_argument("--save-fusion", type=Path, default=None, help="Where to save LOCO-tuned fusion config JSON.")
    p.add_argument("--id-quantile", type=float, default=None, help="Single ID quantile override (e.g. 0.90).")
    p.add_argument("--id-quantiles", type=float, nargs="*", default=None, help="Export multiple quantiles in one run.")
    p.add_argument("--out", type=Path, default=DEFAULT_SUBMISSIONS_DIR / "submission_v3.csv")
    p.add_argument("--out-prefix", type=Path, default=None, help="Prefix for --id-quantiles (writes <prefix>_qXX.csv).")
    p.add_argument("--buffer-only", action="store_true", help="Drop k-NN signals (buffer-only compliance mode).")
    p.add_argument("--buffer-only-out", type=Path, default=None, help="Also export a buffer-only no-kNN submission CSV.")
    p.add_argument("--baseline-sub", type=Path, default=Path("submission.csv"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--val-ratio", type=float, default=0.10)
    p.add_argument("--loco-val-ratio", type=float, default=0.20)
    return p.parse_args()


def _parse_model_weights(items: list[str] | None) -> dict[str, float]:
    out: dict[str, float] = {}
    if not items:
        return out
    for it in items:
        if "=" not in it:
            raise ValueError(f"Expected name=weight, got '{it}'")
        k, v = it.split("=", 1)
        out[k.strip()] = float(v)
    return out


def _discover_subdirs(root: Path, requested: list[str] | None, exclude: set[str] | None = None) -> list[str]:
    excl = exclude or set()
    dirs = sorted(
        [d.name for d in root.iterdir() if d.is_dir() and not d.name.startswith("_") and d.name not in excl]
    )
    if requested:
        missing = [m for m in requested if m not in dirs]
        if missing:
            raise FileNotFoundError(f"Requested {missing} not found in {root} (found {dirs})")
        return list(requested)
    return dirs


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def _get_emb(art: dict[str, np.ndarray], prefix: str) -> tuple[np.ndarray, np.ndarray | None]:
    """Read final & optional mid embeddings transparently across v2 (`*_emb`) and v3 (`*_emb_final`)."""
    if f"{prefix}_emb_final" in art:
        emb_final = art[f"{prefix}_emb_final"]
    else:
        emb_final = art[f"{prefix}_emb"]
    emb_mid = art.get(f"{prefix}_emb_mid", None)
    return emb_final, emb_mid


def _score_finetuned_bundle(
    art: dict[str, np.ndarray],
    num_classes: int,
    knn_k: int,
    query_prefix: str,
) -> tuple[BackboneOODDetector, dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray, np.ndarray]:
    tr_final, tr_mid = _get_emb(art, "train")
    va_final, va_mid = _get_emb(art, "val")
    qr_final, qr_mid = _get_emb(art, query_prefix)

    det = BackboneOODDetector(num_classes=num_classes, knn_k=knn_k).fit(
        train_emb=tr_final,
        train_labels=art["train_labels"],
        train_logits=art["train_logits"],
        head_weight=art["head_weight"],
        head_bias=art["head_bias"],
        val_logits=art["val_logits"],
        val_labels=art["val_labels"],
        train_emb_mid=tr_mid,
    )
    val_scores = det.score(va_final, art["val_logits"], emb_mid=va_mid)
    qry_scores = det.score(qr_final, art[f"{query_prefix}_logits"], emb_mid=qr_mid)
    val_probs = softmax_np(art["val_logits"], temperature=det.temperature)
    qry_probs = softmax_np(art[f"{query_prefix}_logits"], temperature=det.temperature)
    return det, val_scores, qry_scores, val_probs, qry_probs


def _score_frozen_split(
    frozen_art: dict[str, np.ndarray],
    train_idx: np.ndarray,
    train_labels: np.ndarray,
    val_idx: np.ndarray,
    query_idx: np.ndarray | None,
    query_from_test: bool,
    num_classes: int,
    knn_k: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    tr_all_f, tr_all_m = _get_emb(frozen_art, "train")
    tr_f = tr_all_f[train_idx]
    va_f = tr_all_f[val_idx]
    tr_m = tr_all_m[train_idx] if tr_all_m is not None else None
    va_m = tr_all_m[val_idx] if tr_all_m is not None else None

    if query_from_test:
        qr_f, qr_m = _get_emb(frozen_art, "test")
    else:
        assert query_idx is not None
        qr_f = tr_all_f[query_idx]
        qr_m = tr_all_m[query_idx] if tr_all_m is not None else None

    det = BackboneOODDetector(num_classes=num_classes, knn_k=knn_k).fit(
        train_emb=tr_f,
        train_labels=train_labels,
        train_emb_mid=tr_m,
    )
    val_scores = det.score(va_f, emb_mid=va_m)
    qry_scores = det.score(qr_f, emb_mid=qr_m)
    return val_scores, qry_scores


def _print_tail_and_uk(
    label: str,
    val_fused: np.ndarray,
    test_fused: np.ndarray,
    val_labels: np.ndarray,
    test_preds: np.ndarray,
    id_quantile: float,
    closed_acc: float,
    priors: list[float],
) -> float:
    tau = float(np.quantile(val_fused, id_quantile))
    print(f"\n=== Inductive OOD Diagnostics [{label}] (tau={tau:+.4f} at val_q={id_quantile:.3f}) ===")
    print("  Per-class ID val rejection rates (informational):")
    for c, cls in enumerate(KNOWN_CLASSES):
        m = val_labels == c
        rej = float(np.mean(val_fused[m] > tau)) * 100.0
        print(f"    {cls:8s}: {rej:5.2f}%")

    print("\n  Inductive Test Tail Excess (strictly using val quantiles):")
    for q in (0.50, 0.80, 0.88, 0.90, 0.92, 0.95, 0.99):
        thr = float(np.quantile(val_fused, q))
        frac = float(np.mean(test_fused > thr))
        pi_lb = (frac - (1.0 - q)) / q
        print(
            f"    val_q{q*100:4.0f} ({thr:+6.2f}): test>thr = {frac*100:6.2f}% "
            f"(N={(test_fused > thr).sum():4d}) | LB unknown% >= {pi_lb*100:5.1f}%"
        )

    print(f"\n  Implied U × K at val_q={id_quantile:.3f} (closed_acc={closed_acc:.4f}):")
    for p in priors:
        est = estimate_implied_u_k_from_tail(val_fused, test_fused, id_quantile, p, closed_acc=closed_acc)
        print(
            f"    prior p_u={p:.2f}: pred_unk={est['pred_unk']*100:5.2f}% | "
            f"ood_rec={est['tpr_ood']*100:5.1f}% | U={est['U']:.4f} | K={est['K']:.4f} | U*K={est['score']:.4f}"
        )
    return tau


def _write_submission(
    out_path: Path,
    test_ids: np.ndarray,
    test_preds: np.ndarray,
    test_fused: np.ndarray,
    tau: float,
    baseline_sub: Path | None,
) -> None:
    pred_labels = [
        UNKNOWN_LABEL if float(sc) > tau else KNOWN_CLASSES[int(p)]
        for p, sc in zip(test_preds, test_fused)
    ]
    out_df = pd.DataFrame({"id": test_ids, "label": pred_labels})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)

    print(f"\n=== Predicted Test Label Distribution -> {out_path} (N={len(out_df)}) ===")
    vc = out_df["label"].value_counts()
    for lbl in list(KNOWN_CLASSES) + [UNKNOWN_LABEL]:
        cnt = int(vc.get(lbl, 0))
        print(f"  {lbl:8s}: {cnt:4d} ({cnt / len(out_df) * 100:5.2f}%)")

    if baseline_sub is not None and baseline_sub.is_file():
        base_df = pd.read_csv(baseline_sub)
        if len(base_df) == len(out_df) and np.array_equal(base_df["id"].astype(str).to_numpy(), out_df["id"].astype(str).to_numpy()):
            agree = float(np.mean(base_df["label"].to_numpy() == out_df["label"].to_numpy()))
            print(f"  Agreement with baseline {baseline_sub}: {agree * 100:.2f}%")


# ---------------------------------------------------------------------------
# LOCO MODE (Multi-Backbone + Frozen Giants + Calibration Benchmark + Pruning)
# ---------------------------------------------------------------------------

def run_loco_mode(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    ft_models = _discover_subdirs(args.run_dir, args.models, exclude={"frozen"})
    frozen_models: list[str] = []
    frozen_arts: dict[str, dict[str, np.ndarray]] = {}
    if args.frozen_dir is not None and args.frozen_dir.is_dir():
        frozen_models = _discover_subdirs(args.frozen_dir, args.frozen_models)
        for fm in frozen_models:
            fpath = args.frozen_dir / fm / "artifacts.npz"
            if fpath.is_file():
                frozen_arts[fm] = _load_npz(fpath)
        frozen_models = [fm for fm in frozen_models if fm in frozen_arts]

    all_models = ft_models + frozen_models
    first_dir = args.run_dir / ft_models[0]
    fold_names = sorted([d.name for d in first_dir.iterdir() if d.is_dir() and d.name.startswith("loco_fold_")])
    if not fold_names:
        raise FileNotFoundError(f"No loco_fold_* directories found in {first_dir}")

    print(
        f"[stage2:loco] FT models={ft_models} | Frozen={frozen_models} | "
        f"Folds={len(fold_names)} | Priors={args.priors}",
        flush=True,
    )

    loco_splits = None
    labels_str = None
    if frozen_models:
        tr_df = load_train_df(args.data_dir)
        loco_splits = {
            f"loco_fold_{sp['fold']}_{sp['ood_class']}": sp
            for sp in build_loco_splits(tr_df, val_ratio=args.loco_val_ratio, seed=args.seed)
        }
        labels_str = tr_df["label"].to_numpy()

    fold_raw_per_model: list[dict[str, tuple[dict[str, np.ndarray], dict[str, np.ndarray]]]] = []
    fold_disagree: list[tuple[np.ndarray, np.ndarray]] = []
    fold_meta: list[dict[str, Any]] = []

    for fname in fold_names:
        val_probs_all, ood_probs_all = [], []
        per_model_scores: dict[str, tuple[dict[str, np.ndarray], dict[str, np.ndarray]]] = {}
        val_labels = None
        meta_json = None

        for m in ft_models:
            fdir = args.run_dir / m / fname
            art = _load_npz(fdir / "artifacts.npz")
            with open(fdir / "meta.json", encoding="utf-8") as f:
                meta_json = json.load(f)
            num_cls = int(meta_json["num_classes"])
            _, vs, os_, vp, op = _score_finetuned_bundle(art, num_cls, args.knn_k, query_prefix="ood")
            per_model_scores[m] = (vs, os_)
            val_probs_all.append(vp)
            ood_probs_all.append(op)
            val_labels = art["val_labels"]

        assert val_labels is not None and meta_json is not None
        num_cls = int(meta_json["num_classes"])

        if frozen_models and loco_splits is not None and labels_str is not None:
            sp = loco_splits[fname]
            c2i = {c: i for i, c in enumerate(sp["known_classes"])}
            tr_y = np.array([c2i[c] for c in labels_str[sp["train_idx"]]], dtype=np.int64)
            for fm in frozen_models:
                vs_f, os_f = _score_frozen_split(
                    frozen_arts[fm],
                    train_idx=sp["train_idx"],
                    train_labels=tr_y,
                    val_idx=sp["val_id_idx"],
                    query_idx=sp["val_ood_idx"],
                    query_from_test=False,
                    num_classes=num_cls,
                    knn_k=args.knn_k,
                )
                per_model_scores[fm] = (vs_f, os_f)

        ens_val_probs = np.mean(val_probs_all, axis=0)
        ens_ood_probs = np.mean(ood_probs_all, axis=0)
        id_preds = ens_val_probs.argmax(axis=-1)
        ood_preds = ens_ood_probs.argmax(axis=-1)
        fold_disagree.append(
            (cross_model_disagreement(val_probs_all), cross_model_disagreement(ood_probs_all))
        )
        fold_raw_per_model.append(per_model_scores)
        fold_meta.append(
            {
                "fold_name": fname,
                "ood_class": meta_json["ood_class"],
                "num_classes": num_cls,
                "id_preds": id_preds,
                "id_labels": val_labels,
                "ood_preds": ood_preds,
            }
        )

    num_cls = int(fold_meta[0]["num_classes"])

    # Determine available signal keys (union across models)
    avail_sigs = [
        s for s in SIGNAL_NAMES if any(s in fold_raw_per_model[0][m][0] for m in all_models)
    ]

    def _build_fold_signal_views(cal_mode: str, models_subset: list[str], sig_subset: list[str]):
        """Standardize each model's signals per fold, return (agg_by_signal, agg_by_model)."""
        agg_by_sig: list[dict[str, tuple[np.ndarray, np.ndarray]]] = []
        agg_by_model: list[dict[str, tuple[np.ndarray, np.ndarray]]] = []
        for i, fm in enumerate(fold_meta):
            s_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            m_parts: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {m: [] for m in models_subset}
            for s in sig_subset:
                id_p, ood_p = [], []
                for m in models_subset:
                    if s not in fold_raw_per_model[i][m][0]:
                        continue
                    v_raw, o_raw = fold_raw_per_model[i][m][0][s], fold_raw_per_model[i][m][1][s]
                    cal = make_calibrator(cal_mode, num_classes=num_cls).fit(v_raw, fm["id_preds"])
                    vt = cal.transform(v_raw, fm["id_preds"])
                    ot = cal.transform(o_raw, fm["ood_preds"])
                    id_p.append(vt)
                    ood_p.append(ot)
                    m_parts[m].append((vt, ot))
                if id_p:
                    s_map[s] = (np.mean(id_p, axis=0), np.mean(ood_p, axis=0))
            if len(ft_models) >= 2 and "ens_disagree" in sig_subset:
                dv, do = fold_disagree[i]
                cal = make_calibrator(cal_mode, num_classes=num_cls).fit(dv, fm["id_preds"])
                s_map["ens_disagree"] = (cal.transform(dv, fm["id_preds"]), cal.transform(do, fm["ood_preds"]))
            agg_by_sig.append(s_map)
            m_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for m in models_subset:
                if m_parts[m]:
                    m_map[m] = (
                        np.mean([p[0] for p in m_parts[m]], axis=0),
                        np.mean([p[1] for p in m_parts[m]], axis=0),
                    )
            agg_by_model.append(m_map)
        return agg_by_sig, agg_by_model

    # 1. Benchmark Calibration Methods (rank_probit_tail vs log_robust vs global_robust vs per_class)
    print("\n=== Calibration Method Benchmark on LOCO CV (Equal Geometric Signal Fusion) ===")
    cal_bench: dict[str, dict[str, float]] = {}
    for cm in ("rank_probit_tail", "log_robust", "global_robust", "per_class"):
        agg_s, _ = _build_fold_signal_views(cm, all_models, avail_sigs)
        keys = [k for k in avail_sigs if k in agg_s[0]]
        rows = []
        for i, fm in enumerate(fold_meta):
            id_f = np.mean([agg_s[i][k][0] for k in keys], axis=0)
            ood_f = np.mean([agg_s[i][k][1] for k in keys], axis=0)
            rows.append(
                evaluate_loco_fold(
                    id_f, ood_f, fm["id_preds"], fm["id_labels"], fm["ood_preds"],
                    num_known_classes=num_cls, priors=args.priors, cal_mode="none",
                )
            )
        cal_bench[cm] = {
            "auroc": float(np.mean([r["auroc"] for r in rows])),
            "fpr95": float(np.mean([r["fpr95"] for r in rows])),
            "multi_prior_uk": float(np.mean([r["best_multi_prior_score"] for r in rows])),
            "opt_q": float(np.mean([r["best_id_quantile"] for r in rows])),
        }
        print(
            f"  {cm:18s} | AUROC={cal_bench[cm]['auroc']:.4f} | FPR@95={cal_bench[cm]['fpr95']:.4f} | "
            f"MultiPrior U*K={cal_bench[cm]['multi_prior_uk']:.4f} (mean q*={cal_bench[cm]['opt_q']:.3f})"
        )

    # Pick winning global calibration method between Method A (rank_probit_tail) and Method B (log_robust)
    win_cal = max(["rank_probit_tail", "log_robust"], key=lambda c: cal_bench[c]["multi_prior_uk"])
    print(f"  >>> Selected Outlier-Proof Global Calibrator: {win_cal}")

    # 2. Per-Signal LOCO Table (under winning calibrator)
    sigs_with_dis = list(avail_sigs) + (["ens_disagree"] if len(ft_models) >= 2 else [])
    agg_sig, agg_mod = _build_fold_signal_views(win_cal, all_models, sigs_with_dis)
    print(f"\n=== Per-Signal LOCO Summary (cal={win_cal}, averaged across models) ===")
    print(f"  {'Signal':14s} | {'AUROC':>7s} | {'FPR@95':>7s} | {'MultiPrior':>10s} | {'U(ref)':>7s} | {'K(ref)':>7s} | {'opt_q':>6s}")
    print("  " + "-" * 74)
    signal_report: dict[str, dict[str, float]] = {}
    for k in sigs_with_dis:
        if k not in agg_sig[0]:
            continue
        rows = [
            evaluate_loco_fold(
                agg_sig[i][k][0], agg_sig[i][k][1],
                fold_meta[i]["id_preds"], fold_meta[i]["id_labels"], fold_meta[i]["ood_preds"],
                num_known_classes=num_cls, priors=args.priors, cal_mode="none",
            )
            for i in range(len(fold_meta))
        ]
        sm = {
            m: float(np.mean([r[m] for r in rows]))
            for m in ("auroc", "fpr95", "best_multi_prior_score", "U_ref_opt", "K_ref_opt", "best_id_quantile", "closed_acc")
        }
        signal_report[k] = sm
        print(
            f"  {k:14s} | {sm['auroc']:7.4f} | {sm['fpr95']:7.4f} | {sm['best_multi_prior_score']:10.4f} | "
            f"{sm['U_ref_opt']:7.4f} | {sm['K_ref_opt']:7.4f} | {sm['best_id_quantile']:6.3f}"
        )

    # 3. Per-Backbone LOCO Table (including fine-tuned vs frozen, rgb vs asinh, final vs mid!)
    print(f"\n=== Per-Backbone LOCO Summary (cal={win_cal}) ===")
    print(f"  {'Backbone':26s} | {'AUROC':>7s} | {'FPR@95':>7s} | {'MultiPrior':>10s} | {'FinalUK':>8s} | {'MidUK':>8s}")
    print("  " + "-" * 80)
    backbone_report: dict[str, dict[str, float]] = {}
    for m in all_models:
        rows_all, rows_fin, rows_mid = [], [], []
        for i, fm in enumerate(fold_meta):
            v_all, o_all = agg_mod[i][m]
            rows_all.append(
                evaluate_loco_fold(
                    v_all, o_all, fm["id_preds"], fm["id_labels"], fm["ood_preds"],
                    num_known_classes=num_cls, priors=args.priors, cal_mode="none",
                )
            )
            # Final-only vs Mid-only
            fin_keys = [s for s in ("maha", "maha_l2", "maha_pcc", "vim_resid", "knn_multi") if s in fold_raw_per_model[i][m][0]]
            mid_keys = [s for s in ("mid_maha", "mid_knn") if s in fold_raw_per_model[i][m][0]]
            fv, fo = [], []
            for s in fin_keys:
                c_ = make_calibrator(win_cal, num_classes=num_cls).fit(fold_raw_per_model[i][m][0][s], fm["id_preds"])
                fv.append(c_.transform(fold_raw_per_model[i][m][0][s], fm["id_preds"]))
                fo.append(c_.transform(fold_raw_per_model[i][m][1][s], fm["ood_preds"]))
            rows_fin.append(
                evaluate_loco_fold(
                    np.mean(fv, 0), np.mean(fo, 0), fm["id_preds"], fm["id_labels"], fm["ood_preds"],
                    num_known_classes=num_cls, priors=args.priors, cal_mode="none",
                )
            )
            if mid_keys:
                mv, mo = [], []
                for s in mid_keys:
                    c_ = make_calibrator(win_cal, num_classes=num_cls).fit(fold_raw_per_model[i][m][0][s], fm["id_preds"])
                    mv.append(c_.transform(fold_raw_per_model[i][m][0][s], fm["id_preds"]))
                    mo.append(c_.transform(fold_raw_per_model[i][m][1][s], fm["ood_preds"]))
                rows_mid.append(
                    evaluate_loco_fold(
                        np.mean(mv, 0), np.mean(mo, 0), fm["id_preds"], fm["id_labels"], fm["ood_preds"],
                        num_known_classes=num_cls, priors=args.priors, cal_mode="none",
                    )
                )
        bm = {
            "auroc": float(np.mean([r["auroc"] for r in rows_all])),
            "fpr95": float(np.mean([r["fpr95"] for r in rows_all])),
            "multi_prior_uk": float(np.mean([r["best_multi_prior_score"] for r in rows_all])),
            "final_uk": float(np.mean([r["best_multi_prior_score"] for r in rows_fin])),
            "mid_uk": float(np.mean([r["best_multi_prior_score"] for r in rows_mid])) if rows_mid else float("nan"),
        }
        backbone_report[m] = bm
        mid_str = f"{bm['mid_uk']:8.4f}" if np.isfinite(bm["mid_uk"]) else "     N/A"
        print(
            f"  {m:26s} | {bm['auroc']:7.4f} | {bm['fpr95']:7.4f} | {bm['multi_prior_uk']:10.4f} | "
            f"{bm['final_uk']:8.4f} | {mid_str}"
        )

    # 4. Optimize regularized simplex weights over signals AND over backbones (with marginal pruning check)
    opt_sig_keys = [k for k in sigs_with_dis if k in agg_sig[0]]
    opt_sig_weights, opt_q_sig, opt_sig_summary = optimize_fusion_weights_on_loco(
        fold_signals=agg_sig,
        fold_meta=fold_meta,
        signal_keys=opt_sig_keys,
        num_known_classes=num_cls,
        priors=args.priors,
        cal_mode="none",  # Already calibrated per fold using win_cal!
        l2_reg=args.l2_reg,
    )

    # Build per-model optimally-weighted signal scores to learn backbone weights + marginal leave-one-out pruning!
    fold_model_opt: list[dict[str, tuple[np.ndarray, np.ndarray]]] = []
    for i, fm in enumerate(fold_meta):
        mm: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for m in all_models:
            v_sum = np.zeros(len(fm["id_preds"]), dtype=np.float64)
            o_sum = np.zeros(len(fm["ood_preds"]), dtype=np.float64)
            w_tot = 0.0
            for s, w in opt_sig_weights.items():
                if w <= 1e-6 or s not in fold_raw_per_model[i][m][0]:
                    continue
                c_ = make_calibrator(win_cal, num_classes=num_cls).fit(fold_raw_per_model[i][m][0][s], fm["id_preds"])
                v_sum += w * c_.transform(fold_raw_per_model[i][m][0][s], fm["id_preds"])
                o_sum += w * c_.transform(fold_raw_per_model[i][m][1][s], fm["ood_preds"])
                w_tot += w
            if w_tot > 0:
                mm[m] = (v_sum / w_tot, o_sum / w_tot)
        fold_model_opt.append(mm)

    opt_mod_weights, opt_q, opt_mod_summary = optimize_fusion_weights_on_loco(
        fold_signals=fold_model_opt,
        fold_meta=fold_meta,
        signal_keys=all_models,
        num_known_classes=num_cls,
        priors=args.priors,
        cal_mode="none",
        l2_reg=args.l2_reg,
    )

    # Marginal Leave-One-Backbone-Out Pruning Check
    print("\n=== Marginal Leave-One-Backbone-Out Contribution (Smart Pruning Gate) ===")
    pruned_models: list[str] = []
    full_uk = opt_mod_summary["best_multi_prior_score"]
    for m in all_models:
        if len(all_models) <= 2:
            break
        sub = [x for x in all_models if x != m]
        _, _, sub_sum = optimize_fusion_weights_on_loco(
            fold_signals=fold_model_opt,
            fold_meta=fold_meta,
            signal_keys=sub,
            num_known_classes=num_cls,
            priors=args.priors,
            cal_mode="none",
            l2_reg=args.l2_reg,
        )
        delta = full_uk - sub_sum["best_multi_prior_score"]
        flag = "KEEP" if delta > 0.0 else "PRUNE_CANDIDATE (<=0 gain)"
        if delta <= 0.0 and (m.startswith("frozen_") or "asinh" in m):
            pruned_models.append(m)
            flag = "PRUNED (zero/negative marginal gain)"
        print(f"  Drop {m:26s} -> U*K={sub_sum['best_multi_prior_score']:.4f} | marginal={delta:+.4f} | {flag}")

    kept_models = [m for m in all_models if m not in pruned_models]
    if pruned_models:
        opt_mod_weights, opt_q, opt_mod_summary = optimize_fusion_weights_on_loco(
            fold_signals=fold_model_opt,
            fold_meta=fold_meta,
            signal_keys=kept_models,
            num_known_classes=num_cls,
            priors=args.priors,
            cal_mode="none",
            l2_reg=args.l2_reg,
        )
        for pm in pruned_models:
            opt_mod_weights[pm] = 0.0

    # 5. Full Geometry vs Buffer-Only (No-kNN) Comparison
    buf_keys = [k for k in opt_sig_keys if k in BUFFER_ONLY_SIGNALS]
    buf_weights, buf_q, buf_summary = optimize_fusion_weights_on_loco(
        fold_signals=agg_sig,
        fold_meta=fold_meta,
        signal_keys=buf_keys,
        num_known_classes=num_cls,
        priors=args.priors,
        cal_mode="none",
        l2_reg=args.l2_reg,
    )

    print("\n=== Final LOCO-Learned Fusion Summary ===")
    print(f"  Calibration Mode    : {win_cal}")
    print(f"  Mean Closed-Set Acc : {signal_report[opt_sig_keys[0]]['closed_acc']:.4f}")
    print(f"  Full Geometry       : AUROC={opt_mod_summary['mean_auroc']:.4f} | MultiPrior U*K={opt_mod_summary['best_multi_prior_score']:.4f} | q*={opt_q:.3f}")
    print(f"  Buffer-Only (No-kNN): AUROC={buf_summary['mean_auroc']:.4f} | MultiPrior U*K={buf_summary['best_multi_prior_score']:.4f} | q*={buf_q:.3f} (delta={buf_summary['best_multi_prior_score'] - opt_mod_summary['best_multi_prior_score']:+.4f})")
    print("  Learned Signal Weights:")
    for k, w in sorted(opt_sig_weights.items(), key=lambda kv: -kv[1]):
        if w > 1e-4:
            print(f"    {k:14s}: {w:.4f}")
    print("  Learned Backbone Weights:")
    for k, w in sorted(opt_mod_weights.items(), key=lambda kv: -kv[1]):
        print(f"    {k:26s}: {w:.4f}")

    # Per-fold breakdown
    print("\n  Per-Fold Breakdown (Final Fusion at shared q*):")
    print(f"  {'Fold / OOD Class':22s} | {'ClosedAcc':>9s} | {'AUROC':>7s} | {'FPR@95':>7s} | {'U*K@q*':>7s} | {'U@q*':>6s} | {'K@q*':>6s}")
    print("  " + "-" * 78)
    ref_p = min(args.priors, key=lambda x: abs(x - 0.30))
    fold_details = []
    for i, fm in enumerate(fold_meta):
        id_f = sum(opt_mod_weights[m] * fold_model_opt[i][m][0] for m in kept_models)
        ood_f = sum(opt_mod_weights[m] * fold_model_opt[i][m][1] for m in kept_models)
        res = evaluate_loco_fold(
            id_f, ood_f, fm["id_preds"], fm["id_labels"], fm["ood_preds"],
            num_known_classes=num_cls, priors=args.priors, cal_mode="none",
        )
        m_sh = compute_weighted_u_k_at_prior(
            id_f, ood_f, fm["id_preds"], fm["id_labels"], fm["ood_preds"],
            float(np.quantile(id_f, opt_q)), num_cls, ood_prior=ref_p,
        )
        print(
            f"  {fm['fold_name']:22s} | {res['closed_acc']:9.4f} | {res['auroc']:7.4f} | "
            f"{res['fpr95']:7.4f} | {m_sh['score']:7.4f} | {m_sh['U']:6.4f} | {m_sh['K']:6.4f}"
        )
        fold_details.append({"fold": fm["fold_name"], "ood_class": fm["ood_class"], **res, "score_ref_at_qstar": m_sh["score"]})

    save_path = args.save_fusion or (args.run_dir / "fusion_config.json")
    payload = {
        "ft_models": ft_models,
        "frozen_models": frozen_models,
        "pruned_models": pruned_models,
        "kept_models": kept_models,
        "cal_mode": win_cal,
        "knn_k": args.knn_k,
        "priors": list(args.priors),
        "signal_weights": opt_sig_weights,
        "buffer_only_signal_weights": buf_weights,
        "model_weights": opt_mod_weights,
        "id_quantile": opt_q,
        "buffer_only_id_quantile": buf_q,
        "calibration_benchmark": cal_bench,
        "loco_summary": opt_mod_summary,
        "buffer_only_summary": buf_summary,
        "per_signal_summary": signal_report,
        "per_backbone_summary": backbone_report,
        "folds": fold_details,
    }
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[stage2:loco] Saved fusion config -> {save_path} in {time.perf_counter() - t0:.2f}s", flush=True)


# ---------------------------------------------------------------------------
# SUBMIT MODE (Holdout OR 5-Fold OOF Bagging + Optional Frozen Giants)
# ---------------------------------------------------------------------------

def _fuse_models_and_signals(
    all_models: list[str],
    per_model_val: dict[str, dict[str, np.ndarray]],
    per_model_test: dict[str, dict[str, np.ndarray]],
    val_preds: np.ndarray,
    test_preds: np.ndarray,
    val_probs_all: list[np.ndarray],
    test_probs_all: list[np.ndarray],
    signal_weights: dict[str, float],
    model_weights: dict[str, float],
    cal_mode: str,
    num_cls: int,
    allowed_signals: set[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly inductive two-level fusion: calibrated signals -> per-model -> weighted across models."""
    n_val, n_test = len(val_preds), len(test_preds)
    val_total = np.zeros(n_val, dtype=np.float64)
    test_total = np.zeros(n_test, dtype=np.float64)
    used_mw = 0.0

    for m in all_models:
        mw = float(model_weights.get(m, 1.0))
        if mw <= 0.0:
            continue
        mv = np.zeros(n_val, dtype=np.float64)
        mt = np.zeros(n_test, dtype=np.float64)
        used_sw = 0.0
        for s, sw in signal_weights.items():
            if sw <= 0.0 or s == "ens_disagree":
                continue
            if allowed_signals is not None and s not in allowed_signals:
                continue
            if s not in per_model_val[m]:
                continue
            cal = make_calibrator(cal_mode, num_classes=num_cls).fit(per_model_val[m][s], val_preds)
            mv += float(sw) * cal.transform(per_model_val[m][s], val_preds)
            mt += float(sw) * cal.transform(per_model_test[m][s], test_preds)
            used_sw += float(sw)
        if used_sw > 0.0:
            val_total += mw * (mv / used_sw)
            test_total += mw * (mt / used_sw)
            used_mw += mw

    if used_mw <= 0.0:
        raise ValueError("No valid positive model/signal weights matched available signals.")
    val_total /= used_mw
    test_total /= used_mw

    # Optional cross-model disagreement term
    dis_w = float(signal_weights.get("ens_disagree", 0.0))
    if dis_w > 0.0 and len(val_probs_all) >= 2 and (allowed_signals is None or "ens_disagree" in allowed_signals):
        dv = cross_model_disagreement(val_probs_all)
        dt = cross_model_disagreement(test_probs_all)
        cal = make_calibrator(cal_mode, num_classes=num_cls).fit(dv, val_preds)
        val_total = (1.0 - dis_w) * val_total + dis_w * cal.transform(dv, val_preds)
        test_total = (1.0 - dis_w) * test_total + dis_w * cal.transform(dt, test_preds)

    return val_total, test_total


def run_submit_mode(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    ft_models = _discover_subdirs(args.run_dir, args.models, exclude={"frozen"})
    if not ft_models:
        raise FileNotFoundError(f"No model cache subdirectories found under {args.run_dir}")

    frozen_models: list[str] = []
    frozen_arts: dict[str, dict[str, np.ndarray]] = {}
    if args.frozen_dir is not None and args.frozen_dir.is_dir():
        frozen_models = _discover_subdirs(args.frozen_dir, args.frozen_models)
        for fm in frozen_models:
            fpath = args.frozen_dir / fm / "artifacts.npz"
            if fpath.is_file():
                frozen_arts[fm] = _load_npz(fpath)
        frozen_models = [fm for fm in frozen_models if fm in frozen_arts]

    all_models = ft_models + frozen_models
    num_cls = len(KNOWN_CLASSES)

    # Load fusion config or construct defaults
    cli_mw = _parse_model_weights(args.model_weights)
    if args.fusion_config is not None and args.fusion_config.is_file():
        with open(args.fusion_config, encoding="utf-8") as f:
            fcfg = json.load(f)
        cal_mode = str(fcfg.get("cal_mode", args.cal_mode))
        signal_weights = dict(fcfg["signal_weights"])
        buf_signal_weights = dict(fcfg.get("buffer_only_signal_weights", signal_weights))
        cfg_mw = dict(fcfg.get("model_weights", {}))
        # Map pruned models cleanly to 0; unknown new models (e.g. convnextv2_base / eva02_base) inherit average positive FT weight
        pos_ft = [v for k, v in cfg_mw.items() if k in fcfg.get("ft_models", []) and v > 0]
        default_ft_w = float(np.mean(pos_ft)) if pos_ft else 1.0
        model_weights = {}
        for m in all_models:
            if m in cli_mw:
                model_weights[m] = cli_mw[m]
            elif m in cfg_mw:
                model_weights[m] = float(cfg_mw[m])
            elif m in fcfg.get("pruned_models", []):
                model_weights[m] = 0.0
            else:
                model_weights[m] = default_ft_w
        base_q = float(args.id_quantile) if args.id_quantile is not None else float(fcfg["id_quantile"])
        buf_q = float(args.id_quantile) if args.id_quantile is not None else float(fcfg.get("buffer_only_id_quantile", base_q))
        print(f"[stage2:submit] Loaded fusion config {args.fusion_config} (cal={cal_mode}, q*={base_q:.3f})", flush=True)
    else:
        cal_mode = args.cal_mode
        # Detect whether artifacts have emb_mid (v3) or emb only (v2)
        first_m = args.run_dir / ft_models[0]
        sample_npz = first_m / "artifacts.npz" if (first_m / "artifacts.npz").is_file() else sorted(first_m.glob("fold_*/artifacts.npz"))[0]
        with np.load(sample_npz, allow_pickle=False) as d:
            has_mid = "train_emb_mid" in d.files
        signal_weights = dict(DEFAULT_V3_SIGNAL_WEIGHTS if has_mid else DEFAULT_GEOM_SIGNAL_WEIGHTS)
        buf_signal_weights = {k: v for k, v in signal_weights.items() if k in BUFFER_ONLY_SIGNALS}
        model_weights = {m: cli_mw.get(m, 1.0) for m in all_models}
        base_q = float(args.id_quantile) if args.id_quantile is not None else 0.90
        buf_q = base_q
        print(f"[stage2:submit] Using pure-geometry defaults (cal={cal_mode}, q*={base_q:.3f}, has_mid={has_mid})", flush=True)

    # Normalize model weights for clean logging
    mw_sum = sum(max(0.0, v) for v in model_weights.values())
    model_weights = {k: max(0.0, v) / max(mw_sum, 1e-12) for k, v in model_weights.items()}
    print("  Model weights:", {k: round(v, 4) for k, v in model_weights.items()})

    # Detect holdout vs kfold from first fine-tuned model
    is_kfold = not (args.run_dir / ft_models[0] / "artifacts.npz").is_file()
    val_probs_all: list[np.ndarray] = []
    test_probs_all: list[np.ndarray] = []
    per_model_val: dict[str, dict[str, np.ndarray]] = {}
    per_model_test: dict[str, dict[str, np.ndarray]] = {}
    val_labels: np.ndarray | None = None
    test_ids: np.ndarray | None = None
    n_folds_found = 0

    print(f"\n[stage2:submit] Loading & scoring {len(ft_models)} fine-tuned + {len(frozen_models)} frozen model(s):")
    for m in ft_models:
        mdir = args.run_dir / m
        if not is_kfold:
            art = _load_npz(mdir / "artifacts.npz")
            det, vs, ts, vp, tp = _score_finetuned_bundle(art, num_cls, args.knn_k, query_prefix="test")
            va_acc = float(np.mean(vp.argmax(-1) == art["val_labels"]))
            va_f1 = float(f1_score(art["val_labels"], vp.argmax(-1), average="macro", zero_division=0))
            print(f"  {m:24s} | T={det.temperature:.3f} | val_acc={va_acc:.4f} | val_macro_f1={va_f1:.4f}", flush=True)
            per_model_val[m] = vs
            per_model_test[m] = ts
            val_probs_all.append(vp)
            test_probs_all.append(tp)
            val_labels = art["val_labels"]
            test_ids = art["test_ids"]
        else:
            fold_dirs = sorted([d for d in mdir.iterdir() if d.is_dir() and d.name.startswith("fold_")])
            if not fold_dirs:
                raise FileNotFoundError(f"No fold_* dirs in {mdir}")
            n_folds_found = len(fold_dirs)
            oof_vp, oof_y, fold_tp = [], [], []
            oof_vs: dict[str, list[np.ndarray]] = {}
            fold_ts: dict[str, list[np.ndarray]] = {}
            for fd in fold_dirs:
                art = _load_npz(fd / "artifacts.npz")
                _, vs, ts, vp, tp = _score_finetuned_bundle(art, num_cls, args.knn_k, query_prefix="test")
                oof_vp.append(vp)
                oof_y.append(art["val_labels"])
                fold_tp.append(tp)
                for k in vs:
                    # Standardize each fold strictly on that fold's ID val before pooling across folds
                    fcal = make_calibrator(cal_mode, num_classes=num_cls).fit(vs[k], vp.argmax(-1))
                    oof_vs.setdefault(k, []).append(fcal.transform(vs[k], vp.argmax(-1)))
                    fold_ts.setdefault(k, []).append(fcal.transform(ts[k], tp.argmax(-1)))
                test_ids = art["test_ids"]
            vp = np.concatenate(oof_vp, axis=0)
            vl = np.concatenate(oof_y, axis=0)
            tp = np.mean(fold_tp, axis=0)
            va_acc = float(np.mean(vp.argmax(-1) == vl))
            va_f1 = float(f1_score(vl, vp.argmax(-1), average="macro", zero_division=0))
            print(f"  {m:24s} ({len(fold_dirs)} folds OOF) | val_acc={va_acc:.4f} | val_macro_f1={va_f1:.4f}", flush=True)
            per_model_val[m] = {k: np.concatenate(v, axis=0) for k, v in oof_vs.items()}
            per_model_test[m] = {k: np.mean(v, axis=0) for k, v in fold_ts.items()}
            val_probs_all.append(vp)
            test_probs_all.append(tp)
            val_labels = vl

    # Score frozen giants strictly out-of-fold on the EXACT same split(s) as the fine-tuned models!
    if frozen_models:
        tr_df = load_train_df(args.data_dir)
        all_y = tr_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
        for fm in frozen_models:
            if not is_kfold:
                tr_idx, va_idx = build_holdout_split(tr_df, val_ratio=args.val_ratio, seed=args.seed)
                vs, ts = _score_frozen_split(
                    frozen_arts[fm], tr_idx, all_y[tr_idx], va_idx, None, True, num_cls, args.knn_k
                )
                per_model_val[fm] = vs
                per_model_test[fm] = ts
                print(f"  {fm:24s} (frozen holdout) | signals={sorted(vs.keys())}", flush=True)
            else:
                splits = build_kfold_splits(tr_df, n_splits=args.n_splits, seed=args.seed)[:n_folds_found]
                oof_vs_f: dict[str, list[np.ndarray]] = {}
                fold_ts_f: dict[str, list[np.ndarray]] = {}
                for sp in splits:
                    vs, ts = _score_frozen_split(
                        frozen_arts[fm], sp["train_idx"], all_y[sp["train_idx"]], sp["val_idx"], None, True, num_cls, args.knn_k
                    )
                    for k in vs:
                        fcal = make_calibrator(cal_mode, num_classes=num_cls).fit(vs[k])
                        oof_vs_f.setdefault(k, []).append(fcal.transform(vs[k]))
                        fold_ts_f.setdefault(k, []).append(fcal.transform(ts[k]))
                per_model_val[fm] = {k: np.concatenate(v, axis=0) for k, v in oof_vs_f.items()}
                per_model_test[fm] = {k: np.mean(v, axis=0) for k, v in fold_ts_f.items()}
                print(f"  {fm:24s} (frozen {len(splits)}-fold OOF) | signals={sorted(per_model_val[fm].keys())}", flush=True)

    assert val_labels is not None and test_ids is not None

    # Closed-set ensemble prediction (fine-tuned models only)
    ens_val_probs = np.mean(val_probs_all, axis=0)
    ens_test_probs = np.mean(test_probs_all, axis=0)
    val_preds = ens_val_probs.argmax(axis=-1)
    test_preds = ens_test_probs.argmax(axis=-1)
    ens_val_acc = float(np.mean(val_preds == val_labels))
    ens_val_f1 = float(f1_score(val_labels, val_preds, average="macro", zero_division=0))
    print(f"\n  >>> Ensemble Closed-Set {'OOF ' if is_kfold else ''}Val Accuracy = {ens_val_acc:.4f} | Macro-F1 = {ens_val_f1:.4f} (N={len(val_labels)})")

    allowed = set(BUFFER_ONLY_SIGNALS) if args.buffer_only else None
    val_fused, test_fused = _fuse_models_and_signals(
        all_models=all_models,
        per_model_val=per_model_val,
        per_model_test=per_model_test,
        val_preds=val_preds,
        test_preds=test_preds,
        val_probs_all=val_probs_all,
        test_probs_all=test_probs_all,
        signal_weights=buf_signal_weights if args.buffer_only else signal_weights,
        model_weights=model_weights,
        cal_mode=cal_mode,
        num_cls=num_cls,
        allowed_signals=allowed,
    )

    diag_priors = [0.20, 0.25, 0.30, 0.35, 0.40]
    mode_tag = "Buffer-Only No-kNN" if args.buffer_only else "Full Geometry"

    # Always benchmark Buffer-Only (No-kNN) alongside Full Geometry for compliance visibility
    if not args.buffer_only:
        val_buf, test_buf = _fuse_models_and_signals(
            all_models=all_models,
            per_model_val=per_model_val,
            per_model_test=per_model_test,
            val_preds=val_preds,
            test_preds=test_preds,
            val_probs_all=val_probs_all,
            test_probs_all=test_probs_all,
            signal_weights=buf_signal_weights,
            model_weights=model_weights,
            cal_mode=cal_mode,
            num_cls=num_cls,
            allowed_signals=set(BUFFER_ONLY_SIGNALS),
        )
        print("\n=== Full Geometry vs Buffer-Only (No-kNN) Implied U × K Comparison ===")
        for p in (0.25, 0.30, 0.35):
            e_full = estimate_implied_u_k_from_tail(val_fused, test_fused, base_q, p, closed_acc=ens_val_acc)
            e_buf = estimate_implied_u_k_from_tail(val_buf, test_buf, buf_q, p, closed_acc=ens_val_acc)
            print(
                f"  p_u={p:.2f} | Full(q={base_q:.2f}): U*K={e_full['score']:.4f} (unk={e_full['pred_unk']*100:.1f}%) | "
                f"Buffer-Only(q={buf_q:.2f}): U*K={e_buf['score']:.4f} (unk={e_buf['pred_unk']*100:.1f}%) | "
                f"delta={e_buf['score'] - e_full['score']:+.4f}"
            )
        if args.buffer_only_out is not None:
            tau_buf = float(np.quantile(val_buf, buf_q))
            _write_submission(args.buffer_only_out, test_ids, test_preds, test_buf, tau_buf, args.baseline_sub)

    if args.id_quantiles:
        prefix = args.out_prefix or args.out.with_suffix("")
        for q in args.id_quantiles:
            tau = _print_tail_and_uk(mode_tag, val_fused, test_fused, val_labels, test_preds, q, ens_val_acc, diag_priors)
            q_tag = int(round(q * 100))
            out_path = Path(f"{prefix}_q{q_tag:02d}.csv")
            _write_submission(out_path, test_ids, test_preds, test_fused, tau, args.baseline_sub)
    else:
        tau = _print_tail_and_uk(mode_tag, val_fused, test_fused, val_labels, test_preds, base_q, ens_val_acc, diag_priors)
        _write_submission(args.out, test_ids, test_preds, test_fused, tau, args.baseline_sub)

    print(f"\n[stage2:submit] Completed in {time.perf_counter() - t0:.2f}s", flush=True)


def main() -> None:
    run_ood_sign_assertions()
    args = parse_args()
    if args.mode == "loco":
        run_loco_mode(args)
    else:
        run_submit_mode(args)


if __name__ == "__main__":
    main()
