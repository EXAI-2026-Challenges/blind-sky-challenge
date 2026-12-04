"""v2_norm5 Evaluation: <=5M compliance audit, per-signal breakdown, confusion matrix, q sweep CSVs, and invariance audit."""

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
    ASTRO_SIGNALS,
    NORM5_SIGNALS,
    RankProbitCalibrator,
    cross_model_jsd,
    estimate_implied_u_k_from_tail,
    smoothed_val_quantile,
    softmax_np,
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
    """Verify 100% identical predictions and <1e-4 median score diff on shuffled test AND 50% subset."""
    rng = np.random.default_rng(123)
    n = min(sample_n, len(test_ids))
    sub_idx = np.sort(rng.choice(len(test_ids), size=n, replace=False))
    shuf_idx = rng.permutation(sub_idx)
    half_idx = shuf_idx[: n // 2]

    df_shuf, sc_shuf, _, _ = predict_from_images(
        run_name=run_name, images_rgb=test_images[shuf_idx], ids=test_ids[shuf_idx],
        weights_dir=weights_dir, batch_size=32, num_workers=2,
    )
    df_half, sc_half, _, _ = predict_from_images(
        run_name=run_name, images_rgb=test_images[half_idx], ids=test_ids[half_idx],
        weights_dir=weights_dir, batch_size=16, num_workers=2,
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
    assert shuf_match and half_match, "INDUCTIVE INVARIANCE FAILURE!"
    assert float(np.median(shuf_diffs)) < 1e-4 and float(np.median(half_diffs)) < 1e-4, "Median score drift >= 1e-4!"
    print("  >>> INVARIANCE CHECK: PASS (100% strictly inductive)")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate v2_norm5 run (solo or hybrid) + invariance audit + q sweep CSVs.")
    p.add_argument("--run", type=str, required=True, help="Run dir under weights/ (zoobot_v2_solo or zoobot_v2_hybrid).")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS_DIR)
    p.add_argument("--outputs-dir", type=Path, default=DEFAULT_OUTPUTS_DIR)
    p.add_argument("--submissions-dir", type=Path, default=DEFAULT_SUBMISSIONS_DIR)
    p.add_argument("--export-csvs", action="store_true", help="Write submissions/<run>_q{90,92,94,95}.csv.")
    p.add_argument("--skip-invariance", action="store_true")
    p.add_argument("--teacher-diag", action="store_true", help="Diagnostic ceiling evaluation of training-only teacher in outputs/teacher/ (NEVER exports CSVs).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_name = args.run
    ood_cfg = OODConfig()
    print(f"==================== EVALUATE: {run_name} ====================")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_df = load_test_df(args.data_dir)
    test_ids = np.asarray(test_df["id"].astype(str).tolist(), dtype=str)
    test_images = load_test_images_for_df(test_df, args.data_dir / "test", cache_dir=args.cache_dir)

    te_astro_p = args.cache_dir / "_decoded_images" / "test_astro_40d.npy"
    if te_astro_p.is_file():
        test_astro = np.load(te_astro_p)
    else:
        test_astro = extract_astro_batch(test_images, num_threads=8)
        np.save(te_astro_p, test_astro)

    if args.teacher_diag:
        assert not args.export_csvs, "Teacher (>5M) is diagnostic-only and MUST NEVER export submission CSVs!"
        from safetensors.torch import load_file as load_safetensors_torch
        from torch.utils.data import DataLoader
        from data import GalaxyDataset, make_eval_transform
        from models import build_model
        from ood_scoring import InferenceOODEngine
        from predict import extract_d4_fp32

        t_dir = args.outputs_dir / "teacher"
        engine = InferenceOODEngine(t_dir / "teacher_bank.safetensors")
        mk0 = engine.model_keys[0]
        mm = engine.model_meta[mk0]
        sf_path = t_dir / mm["filename"]
        sd = load_safetensors_torch(str(sf_path), device="cpu")
        total_elements = sum(t.numel() for t in sd.values())
        print(f"\n=== Teacher Diagnostic Ceiling Audit (NOT for submission) ===")
        print(f"  Teacher: {mk0} ({sf_path}) | elements: {total_elements:,} (>5M, training-only)")
        net = build_model(mk0, num_classes=len(KNOWN_CLASSES), pretrained=False)
        net.load_inference_state_dict(sd)
        net = net.to(dev).eval()
        ev_tf = make_eval_transform(mm["img_size"], mm["in_chans"], mm["mean"], mm["std"], mm["asinh_alpha"])
        ds = GalaxyDataset(test_images, np.arange(len(test_images), dtype=np.int64), ev_tf, ids=test_ids)
        loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=(dev.type == "cuda"))
        te_feats_by_m = {mk0: extract_d4_fp32(net, loader, dev, use_d4=True)}
        test_preds, test_scores, _ = engine.score_batch(te_feats_by_m, test_astro)
        sub_df = None
        cache_p = t_dir / "analysis_cache_fp32.npz"
        summary_dir = t_dir
    else:
        _, engine, total_elements = verify_and_load_run(run_name, args.weights_dir, dev)
        print(f"\n=== Compliance Parameter Cap Audit ===")
        print(f"  Models loaded: {engine.model_keys} ({engine.model_filenames})")
        print(f"  Total non-bank .safetensors elements: {total_elements:,} / {MAX_INFERENCE_PARAMS:,} (headroom={MAX_INFERENCE_PARAMS - total_elements:,}) -> PASS")

        sub_df, test_scores, test_preds, te_feats_by_m = predict_from_images(
            run_name=run_name, images_rgb=test_images, ids=test_ids,
            weights_dir=args.weights_dir, device=dev, astro_override=test_astro,
        )

        sample_p = args.data_dir / "sample_submission.csv"
        if sample_p.is_file():
            s_df = pd.read_csv(sample_p)
            assert list(sub_df.columns) == list(s_df.columns)
            assert len(sub_df) == len(s_df) and np.array_equal(sub_df["id"].to_numpy(), s_df["id"].astype(str).to_numpy())
        cache_p = args.outputs_dir / run_name / "analysis_cache_fp32.npz"
        summary_dir = args.outputs_dir / run_name

    # Load saved holdout val features and persist test features into analysis_cache_fp32.npz
    with np.load(cache_p) as d:
        cdata = {k: d[k] for k in d.files}

    if len(engine.model_keys) == 1:
        mk0 = engine.model_keys[0]
        va_by_m = {mk0: {"emb_final": cdata["va_f"], "emb_ctr": cdata["va_c"], "logits": cdata["va_lg"]}}
        cdata["te_f"] = te_feats_by_m[mk0]["emb_final"]
        cdata["te_c"] = te_feats_by_m[mk0]["emb_ctr"]
        cdata["te_lg"] = te_feats_by_m[mk0]["logits"]
        cdata["te_a"] = test_astro
    else:
        va_by_m = {
            "zoobot": {"emb_final": cdata["z_va_f"], "emb_ctr": cdata["z_va_c"], "logits": cdata["z_va_lg"]},
            "micro_6ch": {"emb_final": cdata["m_va_f"], "emb_ctr": cdata["m_va_c"], "logits": cdata["m_va_lg"]},
        }
        cdata["z_te_f"] = te_feats_by_m["zoobot"]["emb_final"]
        cdata["z_te_c"] = te_feats_by_m["zoobot"]["emb_ctr"]
        cdata["z_te_lg"] = te_feats_by_m["zoobot"]["logits"]
        cdata["m_te_f"] = te_feats_by_m["micro_6ch"]["emb_final"]
        cdata["m_te_c"] = te_feats_by_m["micro_6ch"]["emb_ctr"]
        cdata["m_te_lg"] = te_feats_by_m["micro_6ch"]["logits"]
        cdata["te_a"] = test_astro
    np.savez(cache_p, **cdata)

    va_y, va_a = cdata["va_y"], cdata["va_a"]
    va_preds, val_scores, _ = engine.score_batch(va_by_m, va_a)
    va_acc = float(np.mean(va_preds == va_y))
    va_f1 = float(f1_score(va_y, va_preds, average="macro", zero_division=0))

    print(f"\n=== Holdout Closed-Set Val Accuracy & Confusion Matrix (N_val={len(va_y)}) ===")
    for mk in engine.model_keys:
        p_m = softmax_np(va_by_m[mk]["logits"], engine.model_meta[mk]["temperature"]).argmax(-1)
        print(f"  {mk:12s} | T={engine.model_meta[mk]['temperature']:.3f} | val_acc={np.mean(p_m == va_y):.4f} | val_f1={f1_score(va_y, p_m, average='macro'):.4f}")
    print(f"  >>> ENSEMBLE/FINAL | val_acc={va_acc:.4f} | val_f1={va_f1:.4f}")

    cm = confusion_matrix(va_y, va_preds, labels=list(range(len(KNOWN_CLASSES))))
    print("\n  Holdout Val Confusion Matrix (rows=true, cols=pred):")
    print("            " + " ".join(f"{c:>7s}" for c in KNOWN_CLASSES))
    for i, c in enumerate(KNOWN_CLASSES):
        print(f"    {c:8s}" + " ".join(f"{cm[i, j]:7d}" for j in range(len(KNOWN_CLASSES))))

    # Per-signal breakdown
    print(f"\n=== Per-Signal & Fused Tail Separation ({run_name}) ===")
    print(f"  {'Signal / Block':26s} | {'pi@50':>6s} | {'pi@90':>6s} | {'pi@92':>6s} | {'pi@94':>6s} | {'pi@95':>6s} | {'UK90(p30)':>9s} | {'UK92(p30)':>9s} | {'UK94(p30)':>9s}")
    print("  " + "-" * 102)

    def _row(label: str, v_arr: np.ndarray, t_arr: np.ndarray) -> dict[str, float]:
        pis = {q: (float(np.mean(t_arr > smoothed_val_quantile(v_arr, q))) - (1 - q)) / q * 100 for q in (0.50, 0.90, 0.92, 0.94, 0.95)}
        u90 = estimate_implied_u_k_from_tail(v_arr, t_arr, 0.90, 0.30, va_acc)["score"]
        u92 = estimate_implied_u_k_from_tail(v_arr, t_arr, 0.92, 0.30, va_acc)["score"]
        u94 = estimate_implied_u_k_from_tail(v_arr, t_arr, 0.94, 0.30, va_acc)["score"]
        print(
            f"  {label:26s} | {pis[0.50]:5.1f}% | {pis[0.90]:5.1f}% | {pis[0.92]:5.1f}% | {pis[0.94]:5.1f}% | {pis[0.95]:5.1f}% | "
            f"{u90:9.4f} | {u92:9.4f} | {u94:9.4f}"
        )
        return pis

    for mk in engine.model_keys:
        v_raw = engine.detectors[mk].score(va_by_m[mk]["emb_final"], va_by_m[mk]["emb_ctr"])
        t_raw = engine.detectors[mk].score(te_feats_by_m[mk]["emb_final"], te_feats_by_m[mk]["emb_ctr"])
        vp_list, tp_list = [], []
        for s in NORM5_SIGNALS:
            cal = engine.calibrators[f"{mk}:{s}"]
            vz, tz = cal.transform(v_raw[s]), cal.transform(t_raw[s])
            vp_list.append(vz)
            tp_list.append(tz)
            _row(f"{mk}:{s}", vz, tz)
        _row(f"{mk}:B_norm5", np.mean(vp_list, 0), np.mean(tp_list, 0))

    va_a_raw = engine.astro_det.score(va_a, va_preds)
    te_a_raw = engine.astro_det.score(test_astro, test_preds)
    v_astro = np.mean([engine.calibrators[s].transform(va_a_raw[s]) for s in ASTRO_SIGNALS], axis=0)
    t_astro = np.mean([engine.calibrators[s].transform(te_a_raw[s]) for s in ASTRO_SIGNALS], axis=0)
    _row("B_astro", v_astro, t_astro)

    if len(engine.model_keys) >= 2 and "ens_jsd_cal" in engine.calibrators:
        vp_unw = [softmax_np(va_by_m[mk]["logits"], engine.model_meta[mk]["temperature"]) for mk in engine.model_keys]
        tp_unw = [softmax_np(te_feats_by_m[mk]["logits"], engine.model_meta[mk]["temperature"]) for mk in engine.model_keys]
        _row("ens_jsd_cal", engine.calibrators["ens_jsd_cal"].transform(cross_model_jsd(vp_unw)), engine.calibrators["ens_jsd_cal"].transform(cross_model_jsd(tp_unw)))

    print("  " + "-" * 102)
    fused_pis = _row(f"FUSED [{run_name}]", val_scores, test_scores)

    print(f"\n=== Smoothed-Quantile Sweep & Class Balance ({run_name}) ===")
    q_summary = {}
    for q in ood_cfg.q_sweep:
        thr = smoothed_val_quantile(val_scores, q)
        is_u = test_scores > thr
        e28 = estimate_implied_u_k_from_tail(val_scores, test_scores, q, 0.28, va_acc, use_smoothed_tau=True)
        e30 = estimate_implied_u_k_from_tail(val_scores, test_scores, q, 0.30, va_acc, use_smoothed_tau=True)
        lbls = [UNKNOWN_LABEL if bool(u) else KNOWN_CLASSES[int(c)] for c, u in zip(test_preds, is_u)]
        vc = pd.Series(lbls).value_counts()
        bal = {c: int(vc.get(c, 0)) for c in list(KNOWN_CLASSES) + [UNKNOWN_LABEL]}
        bal_s = " ".join(f"{c}:{bal[c]:3d}" for c in KNOWN_CLASSES)
        print(
            f"  q={q:.2f} (tau={thr:+.4f}, unk={is_u.mean()*100:5.2f}% [{bal['unknown']:4d}]) | "
            f"UK(p28/p30)={e28['score']:.4f}/{e30['score']:.4f} | {bal_s}"
        )
        q_summary[f"q{int(round(q*100))}"] = {"tau": thr, "unk": float(is_u.mean()*100), "p28": e28["score"], "p30": e30["score"], "bal": bal}
        if args.export_csvs:
            args.submissions_dir.mkdir(parents=True, exist_ok=True)
            out_p = args.submissions_dir / f"{run_name}_q{int(round(q*100)):02d}.csv"
            pd.DataFrame({"id": test_ids, "label": lbls}).to_csv(out_p, index=False)

    summary_p = summary_dir / "eval_summary.json"
    summary_p.write_text(
        json.dumps(
            {
                "run_name": run_name,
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

    if (not args.skip_invariance) and (not args.teacher_diag):
        assert sub_df is not None
        run_invariance_test(run_name, sub_df, test_scores, test_images, test_ids, args.weights_dir)


if __name__ == "__main__":
    main()
