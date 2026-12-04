"""Unified Evaluator for Phase 1 (v4_master, 4.056M) & Phase 2 (zoobot_5fold_lora, 4.746M) with Exact Per-Class Sim302."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
import torch

from astro_features import ASTRO_DIM, extract_astro_batch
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
    simulate_per_class_uk,
    smoothed_val_quantile,
)
from predict import load_test_images_for_df, predict_from_images, verify_and_load_run


def run_invariance_test(
    run_name: str,
    fusion_name: str,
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
        weights_dir=weights_dir, batch_size=32, num_workers=2, fusion_name=fusion_name,
    )
    df_half, sc_half, _, _, _ = predict_from_images(
        run_name=run_name, images_rgb=test_images[half_idx], ids=test_ids[half_idx],
        weights_dir=weights_dir, batch_size=16, num_workers=2, fusion_name=fusion_name,
    )

    ref_lbl = dict(zip(full_df["id"].astype(str), full_df["label"].astype(str)))
    ref_sc = dict(zip(full_df["id"].astype(str), full_scores.astype(np.float64)))

    shuf_match = all(ref_lbl[i] == l for i, l in zip(df_shuf["id"], df_shuf["label"]))
    shuf_diffs = np.array([abs(ref_sc[i] - float(s)) for i, s in zip(df_shuf["id"], sc_shuf)], dtype=np.float64)
    half_match = all(ref_lbl[i] == l for i, l in zip(df_half["id"], df_half["label"]))
    half_diffs = np.array([abs(ref_sc[i] - float(s)) for i, s in zip(df_half["id"], sc_half)], dtype=np.float64)

    print(f"\n=== Strictly Per-Sample Inductive Invariance Audit ({run_name} / {fusion_name}) ===")
    print(f"  Shuffled test (N={len(shuf_idx):4d}) | 100% label match={shuf_match} | med |diff|={np.median(shuf_diffs):.2e} | max |diff|={shuf_diffs.max():.2e}")
    print(f"  50% subset   (N={len(half_idx):4d}) | 100% label match={half_match} | med |diff|={np.median(half_diffs):.2e} | max |diff|={half_diffs.max():.2e}")
    assert shuf_match and half_match, "INDUCTIVE INVARIANCE FAILURE!"
    assert float(np.median(shuf_diffs)) < 1e-4 and float(np.median(half_diffs)) < 1e-4, "Median score drift >= 1e-4!"
    print("  >>> INVARIANCE CHECK: PASS (100% strictly inductive)")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate Phase 1 (v4_master) or Phase 2 (zoobot_5fold_lora) + Exact Sim302.")
    p.add_argument("--run", type=str, required=True)
    p.add_argument("--fusion", type=str, default=None, help="Active fusion (S_v4, S_dual_core, S_dual_master).")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS_DIR)
    p.add_argument("--outputs-dir", type=Path, default=DEFAULT_OUTPUTS_DIR)
    p.add_argument("--submissions-dir", type=Path, default=DEFAULT_SUBMISSIONS_DIR)
    p.add_argument("--export-csvs", action="store_true", help="Write submissions/<run>_q{90,91,92,93,94}.csv.")
    p.add_argument("--skip-invariance", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_name = args.run
    ood_cfg = OODConfig()
    print(f"==================== EVALUATE: {run_name} ====================")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, engine, total_elements = verify_and_load_run(run_name, args.weights_dir, dev)
    active_fusion = args.fusion if args.fusion is not None else engine.active_fusion
    print(f"\n=== Compliance Parameter Cap Audit ===")
    print(f"  Mode: {engine.mode} | Model: {engine.model_filename} | Active fusion: {active_fusion}")
    print(f"  Total non-bank .safetensors elements: {total_elements:,} / {MAX_INFERENCE_PARAMS:,} (headroom={MAX_INFERENCE_PARAMS - total_elements:,}) -> PASS")

    test_df = load_test_df(args.data_dir)
    test_ids = np.asarray(test_df["id"].astype(str).tolist(), dtype=str)
    test_images = load_test_images_for_df(test_df, args.data_dir / "test", cache_dir=args.cache_dir)

    te_astro_p = args.cache_dir / "_decoded_images" / "test_astro_88d.npy"
    if te_astro_p.is_file():
        test_astro = np.load(te_astro_p)
        if test_astro.shape != (len(test_images), ASTRO_DIM):
            test_astro = extract_astro_batch(test_images, num_threads=8)
    else:
        test_astro = extract_astro_batch(test_images, num_threads=8)

    sub_df, test_scores, test_preds, te_ext, te_blocks = predict_from_images(
        run_name=run_name, images_rgb=test_images, ids=test_ids,
        weights_dir=args.weights_dir, device=dev, fusion_name=active_fusion, astro_override=test_astro,
    )

    sample_p = args.data_dir / "sample_submission.csv"
    if sample_p.is_file():
        s_df = pd.read_csv(sample_p)
        assert list(sub_df.columns) == list(s_df.columns)
        assert len(sub_df) == len(s_df) and np.array_equal(sub_df["id"].to_numpy(), s_df["id"].astype(str).to_numpy())

    cache_p = args.outputs_dir / run_name / "analysis_cache_fp32.npz"
    with np.load(cache_p) as d:
        cdata = {k: d[k] for k in d.files}

    if engine.is_dual:
        va_y = cdata["oof_y"]
        va_preds = cdata["oof_preds"]
        va_blocks = {k[len("oof_blk__"):]: cdata[k] for k in cdata if k.startswith("oof_blk__")}
        # Persist test features & blocks cleanly
        cdata["te_f"] = te_ext["mean_feats"]["emb_final"]
        cdata["te_c"] = te_ext["mean_feats"]["emb_ctr"]
        cdata["te_base_f"] = te_ext["base"]["emb_final"]
        cdata["te_base_c"] = te_ext["base"]["emb_ctr"]
        cdata["te_fold_logits"] = np.stack(te_ext["fold_logits"], axis=0)
        cdata["te_preds"] = test_preds
        for k, v in te_blocks.items():
            cdata[f"te_blk__{k}"] = v.astype(np.float32)
        np.savez(cache_p, **cdata)
        # Check fold embedding consistency diagnostic
        pf = te_ext["per_fold"]
        f0 = pf[0]["emb_final"] / np.maximum(np.linalg.norm(pf[0]["emb_final"], axis=1, keepdims=True), 1e-8)
        f1 = pf[1]["emb_final"] / np.maximum(np.linalg.norm(pf[1]["emb_final"], axis=1, keepdims=True), 1e-8)
        print(f"  [Diag] Mean test cosine(fold0, fold1) = {float((f0 * f1).sum(1).mean()):.5f}")
    else:
        va_ext = {
            "emb_final": cdata["va_f"], "emb_ctr": cdata["va_c"],
            "hd_r1_std": cdata["va_hd_r1"], "hd_a180_ch": cdata["va_hd_a180"],
            "b5_r1": cdata["va_b5_r1"], "b5_r2_std": cdata["va_b5_r2"],
            "logits": cdata["va_lg"],
        }
        va_y, va_a = cdata["va_y"], cdata["va_a"]
        va_preds, _, _, va_blocks = engine.score_batch(va_ext, va_a, fusion_name=active_fusion)
        te_s = te_ext["single"]
        cdata["te_f"] = te_s["emb_final"]
        cdata["te_c"] = te_s["emb_ctr"]
        cdata["te_hd_r1"] = te_s["hd_r1_std"]
        cdata["te_hd_a180"] = te_s["hd_a180_ch"]
        cdata["te_b5_r1"] = te_s["b5_r1"]
        cdata["te_b5_r2"] = te_s["b5_r2_std"]
        cdata["te_lg"] = te_s["logits"]
        cdata["te_a"] = test_astro
        for k, v in te_blocks.items():
            cdata[f"te_blk__{k}"] = v.astype(np.float32)
        np.savez(cache_p, **cdata)

    va_acc = float(np.mean(va_preds == va_y))
    va_f1 = float(f1_score(va_y, va_preds, average="macro", zero_division=0))
    print(f"\n=== Closed-Set {'Exact N=10,000 OOF' if engine.is_dual else 'Holdout Val (N=1500)'} Accuracy & Confusion Matrix ===")
    print(f"  closed_acc={va_acc:.4f} | macro_f1={va_f1:.4f} | temps={[round(t, 3) for t in engine.temperatures]}")
    cm = confusion_matrix(va_y, va_preds, labels=list(range(len(KNOWN_CLASSES))))
    print("            " + " ".join(f"{c:>7s}" for c in KNOWN_CLASSES))
    for i, c in enumerate(KNOWN_CLASSES):
        print(f"    {c:8s}" + " ".join(f"{cm[i, j]:7d}" for j in range(len(KNOWN_CLASSES))))

    # Component Ablation Table (Exact Per-Class Sim302!)
    print(f"\n=== Component & Fusion Ablation ({run_name}, Exact Per-Class Sim302) ===")
    print(f"  {'Component / Fusion':18s} | {'pi@50':>6s} | {'pi@90':>6s} | {'pi@91':>6s} | {'pi@92':>6s} | {'pi@93':>6s} | {'pi@94':>6s} | {'Sim90':>7s} | {'Sim91':>7s} | {'Sim92':>7s} | {'Sim93':>7s} | {'Sim94':>7s}")
    print("  " + "-" * 116)

    comp_order = ["B_react5", "B_react5_2side", "B_spatial4", "B_xmod88", "B_studt", "S_v4"]
    if engine.is_dual:
        comp_order = ["B_react5", "B_react5_2side", "B_frozen", "B_rev_drift", "B_spatial4", "B_xmod88", "B_studt", "ens_jsd", "S_v4", "S_dual_core", "S_dual_master"]

    comp_summary = {}
    for cname in comp_order:
        va_s, te_s = va_blocks[cname], te_blocks[cname]
        pis = {q: (float(np.mean(te_s > smoothed_val_quantile(va_s, q))) - (1 - q)) / q * 100 for q in (0.50, 0.90, 0.91, 0.92, 0.93, 0.94)}
        sims = {q: simulate_per_class_uk(va_y, va_preds, va_s, test_preds, te_s, q, 0.302)["score"] for q in (0.90, 0.91, 0.92, 0.93, 0.94)}
        print(
            f"  {cname:18s} | {pis[0.50]:5.1f}% | {pis[0.90]:5.1f}% | {pis[0.91]:5.1f}% | {pis[0.92]:5.1f}% | {pis[0.93]:5.1f}% | {pis[0.94]:5.1f}% | "
            f"{sims[0.90]:7.4f} | {sims[0.91]:7.4f} | {sims[0.92]:7.4f} | {sims[0.93]:7.4f} | {sims[0.94]:7.4f}"
        )
        comp_summary[cname] = {"pis": {str(k): v for k, v in pis.items()}, "sim302": {str(k): v for k, v in sims.items()}}

    # Detailed q89..q94 Sweep on active_fusion (and S_dual_core too if dual!)
    sweeps_to_show = [active_fusion]
    if engine.is_dual and active_fusion != "S_dual_core":
        sweeps_to_show.insert(0, "S_dual_core")

    q_summaries = {}
    for fname in sweeps_to_show:
        vs, ts = va_blocks[fname], te_blocks[fname]
        print(f"\n=== Exact Per-Class Sweep: {run_name} [{fname}] (pi=0.302) ===")
        q_dict = {}
        for q in ood_cfg.q_sweep:
            sim = simulate_per_class_uk(va_y, va_preds, vs, test_preds, ts, q, 0.302)
            thr = sim["tau"]
            is_u = ts > thr
            lbls = [UNKNOWN_LABEL if bool(u) else KNOWN_CLASSES[int(c)] for c, u in zip(test_preds, is_u)]
            vc = pd.Series(lbls).value_counts()
            bal = {c: int(vc.get(c, 0)) for c in list(KNOWN_CLASSES) + [UNKNOWN_LABEL]}
            bal_s = " ".join(f"{c}:{bal[c]:3d}" for c in KNOWN_CLASSES)
            fpr_s = "/".join(f"{x:.1f}" for x in sim["val_fpr_pct"])
            print(
                f"  q={q:.2f} (tau={thr:+.4f}, unk={is_u.mean()*100:5.2f}% [{bal['unknown']:4d}]) | "
                f"Sim302={sim['score']:.4f} (U={sim['U']:.4f} K={sim['K']:.4f}) | {bal_s} | FPR%({fpr_s})"
            )
            q_dict[f"q{int(round(q*100))}"] = {
                "tau": thr, "unk": float(is_u.mean() * 100),
                "sim302": sim["score"], "U": sim["U"], "K": sim["K"],
                "bal": bal, "val_fpr_pct": sim["val_fpr_pct"],
            }
            if args.export_csvs and fname == active_fusion and q in ood_cfg.export_qs:
                args.submissions_dir.mkdir(parents=True, exist_ok=True)
                out_p = args.submissions_dir / f"{run_name}_{fname}_q{int(round(q*100)):02d}.csv"
                pd.DataFrame({"id": test_ids, "label": lbls}).to_csv(out_p, index=False)
        q_summaries[fname] = q_dict

    summary_p = args.outputs_dir / run_name / "eval_summary.json"
    summary_p.write_text(
        json.dumps(
            {
                "run_name": run_name,
                "mode": engine.mode,
                "active_fusion": active_fusion,
                "total_elements": total_elements,
                "closed_acc": va_acc,
                "macro_f1": va_f1,
                "components": comp_summary,
                "sweeps": q_summaries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if not args.skip_invariance:
        run_invariance_test(run_name, active_fusion, sub_df, test_scores, test_images, test_ids, args.weights_dir)


if __name__ == "__main__":
    main()
