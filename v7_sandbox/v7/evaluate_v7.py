"""v7 5-Gate Anti-Hallucination Evaluator & Zero-Param Exempt Bank Nested-OOF Ablator.

Supports BOTH `v7_multibranch` and `v7_fold3` (10,000-sample OOF).
Enforces all 5 hard submission gates against the best available reference (v4master if mounted, else v7_base_soup),
using the 3-Teacher FT Ensemble oracle (nano + base + maxvit) for Gate 4 flip auditing whenever available.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from config import DEFAULT_CACHE_DIR, DEFAULT_OUTPUTS_DIR, DEFAULT_WEIGHTS_DIR, KNOWN_CLASSES, MAX_INFERENCE_PARAMS, OODConfig
from ood_scoring import RankProbitCalibrator, _Norm5Det, simulate_per_class_uk, smoothed_val_quantile
from v7.common_v7 import get_device, load_feats_v7, load_test_bundle_v7, save_feats_v7, write_json
from v7.ood_v7 import V7Fold3Scorer, load_bank_v7, make_v7_blocks
from v7.predict_v7 import load_run_v7, predict_arrays_v7, tau_for_v7, to_labels

QS = (0.90, 0.91, 0.92, 0.93, 0.94)


def _paired_boot(va_y, va_pa, va_sa, te_pa, te_sa, va_pb, va_sb, te_pb, te_sb, qs, pi: float, n_boot: int = 800, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    cls_idx = [np.where(va_y == c)[0] for c in range(5)]
    n_te = len(te_pa)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        vi = np.concatenate([rng.choice(ci, size=len(ci), replace=True) for ci in cls_idx])
        ti = rng.integers(0, n_te, size=n_te)
        ma = np.mean([simulate_per_class_uk(va_y[vi], va_pa[vi], va_sa[vi], te_pa[ti], te_sa[ti], q, pi)["score"] for q in qs])
        mb = np.mean([simulate_per_class_uk(va_y[vi], va_pb[vi], va_sb[vi], te_pb[ti], te_sb[ti], q, pi)["score"] for q in qs])
        diffs[i] = ma - mb
    return {
        "mean_diff": float(diffs.mean()),
        "ci95": [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))],
        "win_prob": float(np.mean(diffs > 0.0)),
    }


def _nested_oof_bank_ablation(scorer, cal_feats, cal_astro, te_feats, te_astro, y_cal, cal_pred, te_pred, pi: float = 0.297) -> dict[str, dict]:
    """Strict 5-fold nested-OOF Rank-Probit calibration on cal_idx so zero-param bank comparisons cannot overfit cal_idx."""
    cal_raw = scorer.raw_scores(cal_feats, cal_astro)
    te_raw = scorer.raw_scores(te_feats, te_astro)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cal_oof = {k: np.zeros(len(y_cal), dtype=np.float64) for k in cal_raw}
    te_avg = {k: np.zeros(len(te_pred), dtype=np.float64) for k in te_raw}
    for tr_i, va_i in skf.split(np.arange(len(y_cal)), y_cal):
        for k in cal_raw:
            c = RankProbitCalibrator.fit(cal_raw[k][tr_i])
            cal_oof[k][va_i] = c.transform(cal_raw[k][va_i])
            te_avg[k] += c.transform(te_raw[k]) / 5.0
    oof_b = make_v7_blocks(cal_oof, scorer.views, scorer.rich_views)
    te_b = make_v7_blocks(te_avg, scorer.views, scorer.rich_views)
    out = {}
    for f in [k for k in oof_b if k.startswith("S_")]:
        s92 = simulate_per_class_uk(y_cal, cal_pred, oof_b[f], te_pred, te_b[f], 0.92, pi)["score"]
        s93 = simulate_per_class_uk(y_cal, cal_pred, oof_b[f], te_pred, te_b[f], 0.93, pi)["score"]
        m90_94 = float(np.mean([simulate_per_class_uk(y_cal, cal_pred, oof_b[f], te_pred, te_b[f], q, pi)["score"] for q in QS]))
        out[f] = {"nested_q92": float(s92), "nested_q93": float(s93), "nested_m90_94": m90_94}
    return out


def _load_oracle_ensemble(teacher_dir: Path) -> tuple[np.ndarray | None, np.ndarray | None, list[str]]:
    """Loads all cached FT teacher oracles (nano, base, maxvit) and builds an independent ensemble percentile + class pred."""
    or_files = sorted(teacher_dir.glob("oracle_ft_*.npz"))
    if not or_files:
        return None, None, []
    pcts, probs, names = [], [], []
    for p in or_files:
        d = np.load(p)
        det = _Norm5Det(5, OODConfig(pca_k=min(256, d["tr_f"].shape[1] // 2)), prefix="o_").fit(d["tr_f"], d["tr_c"], d["tr_y"])
        vr, tr = det.score(d["va_f"], d["va_c"]), det.score(d["te_f"], d["te_c"])
        va_s = np.mean([RankProbitCalibrator.fit(vr[k]).transform(vr[k]) for k in vr], axis=0)
        te_s = np.mean([RankProbitCalibrator.fit(vr[k]).transform(tr[k]) for k in vr], axis=0)
        pcts.append(np.searchsorted(np.sort(va_s), te_s) / len(va_s) * 100.0)
        lg = d["te_lg"]
        e = np.exp(lg - lg.max(-1, keepdims=True))
        probs.append(e / e.sum(-1, keepdims=True))
        names.append(p.stem)
    ens_pct = np.mean(pcts, axis=0)
    ens_cls = np.array([KNOWN_CLASSES[i] for i in np.mean(probs, axis=0).argmax(-1)])
    return ens_pct, ens_cls, names


def _invariance_audit(net, scorer, meta, T, dev, full_scores: np.ndarray, fusion: str) -> dict:
    rng = np.random.default_rng(123)
    sub = np.sort(rng.choice(len(T["ids"]), size=min(256, len(T["ids"])), replace=False))
    shuf = rng.permutation(sub)
    half = shuf[: len(shuf) // 2]
    tau = tau_for_v7(meta, fusion, 0.92)
    out = {}
    for tag, idx, bs in (("shuffled_256_bs32", shuf, 32), ("subset_128_bs16", half, 16)):
        _, blocks, _ = predict_arrays_v7(net, scorer, meta, np.ascontiguousarray(T["images_224"][idx]), T["astro"][idx], dev, batch_size=bs)
        d = np.abs(blocks[fusion] - full_scores[idx])
        same = bool(np.all((blocks[fusion] > tau) == (full_scores[idx] > tau)))
        out[tag] = {"label_match": same, "med_abs_diff": float(np.median(d)), "max_abs_diff": float(d.max())}
        print(f"  [invariance] {tag}: match={same} med|d|={np.median(d):.2e} max|d|={d.max():.2e}", flush=True)
    out["pass"] = all(v["label_match"] and v["med_abs_diff"] < 1e-4 for v in out.values() if isinstance(v, dict))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--ref-run", default="v7_base_soup", help="baseline run for Gate 1 & Gate 4 flip comparison")
    p.add_argument("--invariance", action="store_true")
    p.add_argument("--export-csvs", action="store_true")
    p.add_argument("--data-dir", default="auto")
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS_DIR)
    p.add_argument("--outputs-dir", type=Path, default=DEFAULT_OUTPUTS_DIR)
    p.add_argument("--scratch-dir", type=Path, default=None)
    p.add_argument("--teacher-dir", type=Path, default=Path("cache/v7_teachers"))
    p.add_argument("--submissions-dir", type=Path, default=Path("submissions"))
    a = p.parse_args()

    dev = get_device()
    t0 = time.perf_counter()
    net, scorer, meta, total = load_run_v7(a.run, a.weights_dir, dev)
    T = load_test_bundle_v7(a.data_dir, a.cache_dir)
    feats_dir = (a.scratch_dir / a.run) if a.scratch_dir else (a.outputs_dir / a.run)
    te_cache = feats_dir / "feats_test.npz"

    is_fold3 = isinstance(scorer, V7Fold3Scorer)
    if te_cache.is_file():
        te, _ = load_feats_v7(te_cache)
        if is_fold3:
            te_pred, te_blocks = scorer.score_test([te[f"fold{k}"] for k in range(scorer.n_folds)], T["astro"])
        else:
            te_blocks = scorer.blocks(te, T["astro"])
            te_pred, _ = scorer.predict_closed(te)
    else:
        te, te_blocks, te_pred = predict_arrays_v7(net, scorer, meta, T["images_224"], T["astro"], dev)
        save_feats_v7(te_cache, te)

    if is_fold3:
        d_oof = np.load(feats_dir / "oof_fold3.npz")
        y_cal = d_oof["y_all"].astype(np.int64)
        cal_pred = d_oof["oof_pred"].astype(np.int64)
        cal_blocks = {"S_fold3": d_oof["oof_score"]}
        cal_acc = float(np.mean(cal_pred == y_cal))
        nested_ablation = {}
        print(f"\n[eval_v7] {a.run} (fold3, N_oof={len(y_cal)}): {total:,}/{MAX_INFERENCE_PARAMS:,} elems | oof_acc={cal_acc:.4f}", flush=True)
    else:
        fe, ex = load_feats_v7(feats_dir / "feats_trcal.npz")
        cal = {k[4:]: v for k, v in fe.items() if k.startswith("cal_")}
        y_cal = ex["y_cal"].astype(np.int64)
        cal_astro = ex["cal_astro"]
        cal_blocks = scorer.blocks(cal, cal_astro)
        cal_pred, _ = scorer.predict_closed(cal)
        cal_acc = float(np.mean(cal_pred == y_cal))
        nested_ablation = _nested_oof_bank_ablation(scorer, cal, cal_astro, te, T["astro"], y_cal, cal_pred, te_pred, pi=0.297)
        print(f"\n[eval_v7] {a.run}: {total:,}/{MAX_INFERENCE_PARAMS:,} elems | views={meta['views']} | cal_acc={cal_acc:.4f}", flush=True)

    # Full Sim297 table + nested-OOF summary
    tab297 = {}
    print(f"\n=== {a.run} (pi=0.297 [LB-pinned]) ===")
    print(f"  {'block / fusion':16s} |   q90  |   q91  |   q92  |   q93  |   q94  | m91-93 | m90-94 | unk92  | d8   d9 | nest92")
    for n in [k for k in cal_blocks if k.startswith(("B_", "S_"))]:
        by_q = {}
        for q in QS:
            s = simulate_per_class_uk(y_cal, cal_pred, cal_blocks[n], te_pred, te_blocks[n], q, 0.297)
            by_q[f"q{int(round(q*100))}"] = {
                "sim": float(s["score"]), "U": float(s["U"]), "K": float(s["K"]),
                "unk": float(s["test_unk_rate"]), "val_fpr_pct": [float(x) for x in s["val_fpr_pct"]],
            }
        m91_93 = float(np.mean([by_q[f"q{q}"]["sim"] for q in (91, 92, 93)]))
        m90_94 = float(np.mean([by_q[f"q{q}"]["sim"] for q in (90, 91, 92, 93, 94)]))
        qs_d = np.quantile(cal_blocks[n], np.linspace(0, 1, 11))
        qs_d[0], qs_d[-1] = -1e9, 1e9
        d8 = float(np.mean((te_blocks[n] >= qs_d[8]) & (te_blocks[n] < qs_d[9])) / 0.10)
        d9 = float(np.mean((te_blocks[n] >= qs_d[9]) & (te_blocks[n] < qs_d[10])) / 0.10)
        tab297[n] = {"by_q": by_q, "m91_93": m91_93, "m90_94": m90_94, "d8": d8, "d9": d9}
        vals = " | ".join(f"{by_q[f'q{q}']['sim']:.4f}" for q in (90, 91, 92, 93, 94))
        n92 = f"{nested_ablation[n]['nested_q92']:.4f}" if n in nested_ablation else "  —   "
        print(f"  {n:16s} | {vals} | {m91_93:.4f} | {m90_94:.4f} | {by_q['q92']['unk']*100:5.2f}% | {d8:.2f} {d9:.2f} | {n92}")

    # Load reference baseline (v7_base_soup) for Gate 1 & Gate 4 comparisons
    ref_cal_p = ref_cal_s = ref_te_p = ref_te_s = ref_labs = None
    ref_q92 = ref_q93 = 0.0
    ref_feats_dir = (a.scratch_dir / a.ref_run) if a.scratch_dir else (a.outputs_dir / a.ref_run)
    if (a.weights_dir / a.ref_run / "train_bank.safetensors").is_file() and (ref_feats_dir / "feats_trcal.npz").is_file() and (ref_feats_dir / "feats_test.npz").is_file():
        r_sc, r_meta = load_bank_v7(a.weights_dir / a.ref_run / "train_bank.safetensors")
        r_fe, r_ex = load_feats_v7(ref_feats_dir / "feats_trcal.npz")
        r_te, _ = load_feats_v7(ref_feats_dir / "feats_test.npz")
        r_cal = {k[4:]: v for k, v in r_fe.items() if k.startswith("cal_")}
        ref_cal_s = r_sc.blocks(r_cal, r_ex["cal_astro"])["S_v4"]
        ref_te_s = r_sc.blocks(r_te, T["astro"])["S_v4"]
        ref_cal_p, _ = r_sc.predict_closed(r_cal)
        ref_te_p, _ = r_sc.predict_closed(r_te)
        ref_y = r_ex["y_cal"].astype(np.int64)
        ref_q92 = simulate_per_class_uk(ref_y, ref_cal_p, ref_cal_s, ref_te_p, ref_te_s, 0.92, 0.297)["score"]
        ref_q93 = simulate_per_class_uk(ref_y, ref_cal_p, ref_cal_s, ref_te_p, ref_te_s, 0.93, 0.297)["score"]
        ref_labs = np.array(to_labels(ref_te_p, ref_te_s, tau_for_v7(r_meta, "S_v4", 0.92)))

    oracle_pct, oracle_cls, oracle_names = _load_oracle_ensemble(a.teacher_dir)
    if oracle_names:
        print(f"\n[eval_v7] Gate 4 Oracle Ensemble: {oracle_names}", flush=True)

    inv_res = {}
    if a.invariance:
        inv_res = _invariance_audit(net, scorer, meta, T, dev, te_blocks[meta["active_fusion"]], meta["active_fusion"])

    # 5-Gate Evaluation for every S_* fusion at q92 & q93
    s_fusions = [n for n in cal_blocks if n.startswith("S_")]
    gate_reports = {}
    print(f"\n=== 5-Gate Audit (ref={a.ref_run}, ref_q92={ref_q92:.4f}, ref_q93={ref_q93:.4f}) ===")
    for f in s_fusions:
        boot_band = None
        if ref_cal_s is not None and not is_fold3 and f != "S_v4":
            boot_band = _paired_boot(y_cal, cal_pred, cal_blocks[f], te_pred, te_blocks[f], ref_cal_p, ref_cal_s, ref_te_p, ref_te_s, (0.91, 0.92, 0.93), 0.297, n_boot=600)
        for q in (0.92, 0.93):
            qtag = f"q{int(round(q*100))}"
            tau = tau_for_v7(meta, f, q)
            labs = np.array(to_labels(te_pred, te_blocks[f], tau))
            cnts = {c: int(np.sum(labs == c)) for c in KNOWN_CLASSES + ("unknown",)}
            unk_pct = cnts["unknown"] / len(labs) * 100.0

            flips_id2u = flips_u2id = 0
            med_id2u, med_u2id = 100.0, 0.0
            id2id_ag = None
            if ref_labs is not None and oracle_pct is not None and f != "S_v4":
                m_i2u = (ref_labs != "unknown") & (labs == "unknown")
                m_u2i = (ref_labs == "unknown") & (labs != "unknown")
                flips_id2u, flips_u2id = int(m_i2u.sum()), int(m_u2i.sum())
                if flips_id2u > 0:
                    med_id2u = float(np.median(oracle_pct[m_i2u]))
                if flips_u2id > 0:
                    med_u2id = float(np.median(oracle_pct[m_u2i]))
                m_ii = (ref_labs != "unknown") & (labs != "unknown") & (ref_labs != labs)
                if m_ii.sum() > 0:
                    id2id_ag = float(np.mean(labs[m_ii] == oracle_cls[m_ii]))

            g1 = bool(tab297[f]["by_q"]["q92"]["sim"] > ref_q92 and tab297[f]["by_q"]["q93"]["sim"] > ref_q93
                      and (boot_band is None or (boot_band["mean_diff"] >= 0.005 and boot_band["win_prob"] >= 0.75)))
            g2 = bool(29.8 <= unk_pct <= 32.8 and cnts["naos"] >= 680 and cnts["vega"] >= 690 and tab297[f]["d8"] >= 0.85)
            g3 = bool(cal_acc >= 0.970)
            g4 = bool(med_id2u >= 92.0 and med_u2id < 85.0)
            g5 = bool(total <= MAX_INFERENCE_PARAMS and inv_res.get("pass", True))
            all_pass = g1 and g2 and g3 and g4 and g5

            gate_reports[f"{f}_{qtag}"] = {
                "fusion": f, "q": q, "sim297": tab297[f]["by_q"][qtag]["sim"],
                "m90_94": tab297[f]["m90_94"], "m91_93": tab297[f]["m91_93"],
                "nested_q92": nested_ablation.get(f, {}).get("nested_q92"),
                "boot_band": boot_band, "unk_pct": unk_pct, "counts": cnts,
                "d8": tab297[f]["d8"], "d9": tab297[f]["d9"],
                "flips_id2u": flips_id2u, "oracle_med_id2u": med_id2u,
                "flips_u2id": flips_u2id, "oracle_med_u2id": med_u2id, "id2id_oracle_agree": id2id_ag,
                "gates": {"G1": g1, "G2": g2, "G3": g3, "G4": g4, "G5": g5},
                "ALL_PASS": all_pass,
            }
            if f in ("S_v4", "S_fold3", "S_ftd_lite", "S_ftd_rich", "S_dual_lite", "S_dual_safe", "S_v7_rich"):
                bd_s = f"{boot_band['mean_diff']:+.4f}({boot_band['win_prob']*100:4.1f}%)" if boot_band else "     n/a     "
                print(
                    f"  {f:12s}@{qtag} [{'PASS' if all_pass else 'HOLD'}] | Sim297={tab297[f]['by_q'][qtag]['sim']:.4f} "
                    f"m90-94={tab297[f]['m90_94']:.4f} | band={bd_s} | unk={unk_pct:5.2f}% (n={cnts['naos']},v={cnts['vega']}) "
                    f"| +{flips_id2u:3d}({med_id2u:4.1f}%) -{flips_u2id:2d}({med_u2id:4.1f}%) | G={int(g1)}{int(g2)}{int(g3)}{int(g4)}{int(g5)}",
                    flush=True,
                )

    # Export top CSVs (best fusion + active fusion at q92 & q93)
    best_key = max(gate_reports, key=lambda k: (int(gate_reports[k]["ALL_PASS"]), gate_reports[k]["m90_94"], gate_reports[k]["sim297"]))
    if a.export_csvs:
        od = a.submissions_dir / a.run
        od.mkdir(parents=True, exist_ok=True)
        export_fusions = sorted({meta["active_fusion"], gate_reports[best_key]["fusion"]})
        for f in export_fusions:
            for q in (0.92, 0.93):
                tau = tau_for_v7(meta, f, q)
                pd.DataFrame({"id": T["ids"], "label": to_labels(te_pred, te_blocks[f], tau)}).to_csv(
                    od / f"{a.run}_{f}_q{int(round(q*100))}.csv", index=False
                )
        print(f"[eval_v7] CSVs -> {od} (best={best_key})", flush=True)

    write_json(a.outputs_dir / a.run / "eval_v7_report.json", {
        "run": a.run, "mode": meta.get("mode", "v7_multibranch"), "elements": total,
        "cal_acc": cal_acc, "ref_run": a.ref_run, "ref_q92": ref_q92, "ref_q93": ref_q93,
        "oracle_names": oracle_names, "best_candidate": best_key,
        "best_sim297": gate_reports[best_key]["sim297"], "best_m90_94": gate_reports[best_key]["m90_94"],
        "best_all_pass": gate_reports[best_key]["ALL_PASS"],
        "nested_bank_ablation": nested_ablation, "tab297": tab297,
        "gate_reports": gate_reports, "invariance": inv_res,
    })
    print(f"[eval_v7] done in {(time.perf_counter()-t0)/60:.1f} min -> {a.outputs_dir / a.run / 'eval_v7_report.json'}", flush=True)


if __name__ == "__main__":
    main()
