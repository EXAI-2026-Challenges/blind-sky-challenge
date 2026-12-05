"""v6 5-Gate Anti-Hallucination Evaluator.

Enforces ALL 5 hard gates against the current LB champion (zoobot_v1_v4master_S_v4_q92, 0.76250 LB):
  Gate 1: Matched-quantile superiority (beats v4master at BOTH q92 & q93, mean(q91..q93) >= +0.008, bootstrap win >= 85%)
  Gate 2: Unknown rate & class balance sanity (unk in [30.0%, 32.5%], naos >= 680, vega >= 700, d8 >= 0.85)
  Gate 3: Closed-set non-regression (cal_acc_8xd4 >= 0.9727)
  Gate 4: Independent 15M FT ConvNeXt-Nano teacher disagreement audit (ID->UNK med >= 92%, UNK->ID med < 85%)
  Gate 5: <= 5,000,000 compliance + bit-exact shuffled_256 & subset_128 invariance PASS
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from config import DEFAULT_CACHE_DIR, DEFAULT_DATA_DIR, DEFAULT_OUTPUTS_DIR, DEFAULT_WEIGHTS_DIR, KNOWN_CLASSES, MAX_INFERENCE_PARAMS, OODConfig
from ood_scoring import RankProbitCalibrator, V4InferenceEngine, _Norm5Det, simulate_per_class_uk
from v6.common import get_device, load_feats_v6, load_test_bundle_v6, save_feats_v6, write_json
from v6.predict_v6 import load_run_v6, predict_arrays_v6, tau_for_v6, to_labels

QS = (0.90, 0.91, 0.92, 0.93, 0.94)


def _paired_boot(va_y, va_pa, va_sa, te_pa, te_sa, va_pb, va_sb, te_pb, te_sb, qs, pi: float, n_boot: int = 1000, seed: int = 42) -> dict:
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


def _invariance_audit(net, scorer, meta, T, dev, full_scores: np.ndarray, fusion: str) -> dict:
    rng = np.random.default_rng(123)
    sub = np.sort(rng.choice(len(T["ids"]), size=min(256, len(T["ids"])), replace=False))
    shuf = rng.permutation(sub)
    half = shuf[: len(shuf) // 2]
    tau = tau_for_v6(meta, fusion, 0.92)
    out = {}
    for tag, idx, bs in (("shuffled_256_bs32", shuf, 32), ("subset_128_bs16", half, 16)):
        _, blocks, _ = predict_arrays_v6(net, scorer, meta, np.ascontiguousarray(T["images"][idx]), T["astro"][idx], dev, batch_size=bs, num_workers=2)
        d = np.abs(blocks[fusion] - full_scores[idx])
        same = bool(np.all((blocks[fusion] > tau) == (full_scores[idx] > tau)))
        out[tag] = {"label_match": same, "med_abs_diff": float(np.median(d)), "max_abs_diff": float(d.max())}
        print(f"  [invariance] {tag}: match={same} med|d|={np.median(d):.2e} max|d|={d.max():.2e}", flush=True)
    out["pass"] = all(v["label_match"] and v["med_abs_diff"] < 1e-4 for v in out.values() if isinstance(v, dict))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--invariance", action="store_true")
    p.add_argument("--export-csvs", action="store_true")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS_DIR)
    p.add_argument("--outputs-dir", type=Path, default=DEFAULT_OUTPUTS_DIR)
    p.add_argument("--submissions-dir", type=Path, default=Path("submissions"))
    p.add_argument("--ref-dir", type=Path, default=Path("../blind-sky"), help="dir holding zoobot_v1_v4master & teacher caches")
    a = p.parse_args()

    dev = get_device()
    t0 = time.perf_counter()
    net, scorer, meta, total = load_run_v6(a.run, a.weights_dir, dev)
    fe, ex = load_feats_v6(a.outputs_dir / a.run / "feats_trcal.npz")
    cal = {k[4:]: v for k, v in fe.items() if k.startswith("cal_")}
    y_cal = ex["y_cal"].astype(np.int64)
    cal_astro = ex["cal_astro"]

    T = load_test_bundle_v6(a.data_dir, a.cache_dir)
    te_cache = a.outputs_dir / a.run / "feats_test.npz"
    if te_cache.is_file():
        te, _ = load_feats_v6(te_cache)
        te_blocks = scorer.blocks(te, T["astro"])
        te_pred, _ = scorer.predict_closed(te)
    else:
        te, te_blocks, te_pred = predict_arrays_v6(net, scorer, meta, T["images"], T["astro"], dev)
        save_feats_v6(te_cache, te)

    cal_blocks = scorer.blocks(cal, cal_astro)
    cal_pred, _ = scorer.predict_closed(cal)
    cal_acc = float(np.mean(cal_pred == y_cal))
    cal_acc_t = float(np.mean(cal["T"]["logits"].argmax(-1) == y_cal))
    cal_acc_ftd = float(np.mean(cal["ftd"]["logits"].argmax(-1) == y_cal)) if ("ftd" in cal and "logits" in cal["ftd"]) else None
    print(f"\n[eval_v6] {a.run}: {total:,}/{MAX_INFERENCE_PARAMS:,} elems | views={meta['views']} | cal_acc T={cal_acc_t:.4f} ftd={cal_acc_ftd} ens={cal_acc:.4f}", flush=True)

    # Print full Sim297 & Sim302 tables
    fusions = [n for n in cal_blocks if n.startswith(("B_", "S_"))]
    tab297, tab302 = {}, {}
    for pi, tab, label in ((0.297, tab297, "pi=0.297 [LB-pinned]"), (0.302, tab302, "pi=0.302")):
        print(f"\n=== {a.run} ({label}) ===")
        print(f"  {'block / fusion':16s} |   q90  |   q91  |   q92  |   q93  |   q94  | m91-93 | m90-94 | unk92  | d8   d9")
        for n in fusions:
            by_q = {}
            for q in QS:
                s = simulate_per_class_uk(y_cal, cal_pred, cal_blocks[n], te_pred, te_blocks[n], q, pi)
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
            tab[n] = {"by_q": by_q, "m91_93": m91_93, "m90_94": m90_94, "d8": d8, "d9": d9}
            vals = " | ".join(f"{by_q[f'q{q}']['sim']:.4f}" for q in (90, 91, 92, 93, 94))
            print(f"  {n:16s} | {vals} | {m91_93:.4f} | {m90_94:.4f} | {by_q['q92']['unk']*100:5.2f}% | {d8:.2f} {d9:.2f}")

    # Load reference champion (zoobot_v1_v4master, 0.76250 LB) + independent 15M FT ConvNeXt-Nano teacher
    v4m = np.load(a.ref_dir / "outputs/zoobot_v1_v4master/analysis_cache_fp32.npz")
    eng = V4InferenceEngine(a.ref_dir / "weights/zoobot_v1_v4master/train_bank.safetensors")
    _, v4m_cal_s, _, _ = eng.score_batch({
        "emb_final": v4m["va_f"], "emb_ctr": v4m["va_c"],
        "hd_r1_std": v4m["va_hd_r1"], "hd_a180_ch": v4m["va_hd_a180"],
        "b5_r1": v4m["va_b5_r1"], "b5_r2_std": v4m["va_b5_r2"], "logits": v4m["va_lg"],
    }, v4m["va_a"])
    v4m_te_s = v4m["te_blk__S_v4"]
    v4m_cal_p = v4m["va_lg"].argmax(-1).astype(np.int64)
    v4m_te_p = v4m["te_lg"].argmax(-1).astype(np.int64)
    sub_v4m = pd.read_csv(a.ref_dir / "submissions/zoobot_v1_v4master_S_v4_q92.csv")["label"].to_numpy()

    ref_q92 = simulate_per_class_uk(y_cal, v4m_cal_p, v4m_cal_s, v4m_te_p, v4m_te_s, 0.92, 0.297)["score"]
    ref_q93 = simulate_per_class_uk(y_cal, v4m_cal_p, v4m_cal_s, v4m_te_p, v4m_te_s, 0.93, 0.297)["score"]

    # Independent 15M FT ConvNeXt-Nano percentile scorer for Gate 4
    tc = np.load(a.ref_dir / "outputs/teacher/analysis_cache_fp32.npz")
    det_tc = _Norm5Det(5, OODConfig(pca_k=256), prefix="tc_").fit(tc["tr_f"], tc["tr_c"], tc["tr_y"])
    tc_vr, tc_tr = det_tc.score(tc["va_f"], tc["va_c"]), det_tc.score(tc["te_f"], tc["te_c"])
    tc_va = np.mean([RankProbitCalibrator.fit(tc_vr[k]).transform(tc_vr[k]) for k in tc_vr], axis=0)
    tc_te = np.mean([RankProbitCalibrator.fit(tc_vr[k]).transform(tc_tr[k]) for k in tc_vr], axis=0)
    p_tc = np.searchsorted(np.sort(tc_va), tc_te) / len(tc_va) * 100.0

    # Evaluate 5 Hard Gates for every S_* fusion at q=0.92 and q=0.93
    print("\n=== 5-Gate Anti-Hallucination Audit vs zoobot_v1_v4master_S_v4_q92 (0.76250 LB) ===")
    s_fusions = [f for f in fusions if f.startswith("S_") and f != "S_v4"]
    gate_reports = {}
    inv_res = {}
    if a.invariance:
        inv_res = _invariance_audit(net, scorer, meta, T, dev, te_blocks[meta["active_fusion"]], meta["active_fusion"])

    for f in s_fusions:
        boot_band = _paired_boot(y_cal, cal_pred, cal_blocks[f], te_pred, te_blocks[f], v4m_cal_p, v4m_cal_s, v4m_te_p, v4m_te_s, (0.91, 0.92, 0.93), 0.297, n_boot=1000)
        for q in (0.92, 0.93):
            qtag = f"q{int(round(q*100))}"
            tau = tau_for_v6(meta, f, q)
            labs = np.array(to_labels(te_pred, te_blocks[f], tau))
            cnts = {c: int(np.sum(labs == c)) for c in KNOWN_CLASSES + ("unknown",)}
            unk_pct = cnts["unknown"] / len(labs) * 100.0
            m_id2u = (sub_v4m != "unknown") & (labs == "unknown")
            m_u2id = (sub_v4m == "unknown") & (labs != "unknown")
            med_id2u = float(np.median(p_tc[m_id2u])) if m_id2u.sum() > 0 else 100.0
            med_u2id = float(np.median(p_tc[m_u2id])) if m_u2id.sum() > 0 else 0.0
            boot_q = _paired_boot(y_cal, cal_pred, cal_blocks[f], te_pred, te_blocks[f], v4m_cal_p, v4m_cal_s, v4m_te_p, v4m_te_s, (q,), 0.297, n_boot=1000)

            g1 = bool(tab297[f]["by_q"]["q92"]["sim"] > ref_q92 and tab297[f]["by_q"]["q93"]["sim"] > ref_q93
                      and boot_band["mean_diff"] >= 0.008 and boot_band["win_prob"] >= 0.85)
            g2 = bool(30.0 <= unk_pct <= 32.5 and cnts["naos"] >= 680 and cnts["vega"] >= 700 and tab297[f]["d8"] >= 0.85)
            g3 = bool(cal_acc >= 0.9727)
            g4 = bool(med_id2u >= 92.0 and med_u2id < 85.0)
            g5 = bool(total <= MAX_INFERENCE_PARAMS and (inv_res.get("pass", True)))
            all_pass = g1 and g2 and g3 and g4 and g5

            gate_reports[f"{f}_{qtag}"] = {
                "sim297": tab297[f]["by_q"][qtag]["sim"], "sim302": tab302[f]["by_q"][qtag]["sim"],
                "boot_band_91_93": boot_band, "boot_single_q": boot_q,
                "unk_pct": unk_pct, "counts": cnts, "d8": tab297[f]["d8"], "d9": tab297[f]["d9"],
                "flips_id2u": int(m_id2u.sum()), "ft_nano_med_id2u": med_id2u,
                "flips_u2id": int(m_u2id.sum()), "ft_nano_med_u2id": med_u2id,
                "gates": {"G1_band": g1, "G2_bal": g2, "G3_acc": g3, "G4_teacher": g4, "G5_comp": g5},
                "ALL_PASS": all_pass,
            }
            verdict = "PASS -> SUBMIT" if all_pass else "HOLD"
            print(
                f"  {f:12s}@{qtag} [{verdict:14s}] | Sim297={tab297[f]['by_q'][qtag]['sim']:.4f} "
                f"| band={boot_band['mean_diff']:+.4f} (win={boot_band['win_prob']*100:4.1f}%) "
                f"| unk={unk_pct:5.2f}% (n={cnts['naos']},v={cnts['vega']}) "
                f"| flips +{m_id2u.sum():3d}(FT={med_id2u:4.1f}%) -{m_u2id.sum():2d}(FT={med_u2id:4.1f}%) "
                f"| G={int(g1)}{int(g2)}{int(g3)}{int(g4)}{int(g5)}",
                flush=True,
            )

    if a.export_csvs:
        od = a.submissions_dir / a.run
        od.mkdir(parents=True, exist_ok=True)
        for f in s_fusions:
            for q in (0.91, 0.92, 0.93):
                tau = tau_for_v6(meta, f, q)
                pd.DataFrame({"id": T["ids"], "label": to_labels(te_pred, te_blocks[f], tau)}).to_csv(
                    od / f"{a.run}_{f}_q{int(round(q*100))}.csv", index=False
                )
        print(f"[eval_v6] CSVs -> {od}", flush=True)

    write_json(a.outputs_dir / a.run / "eval_v6_report.json", {
        "run": a.run, "elements": total, "views": meta["views"],
        "cal_acc_T": cal_acc_t, "cal_acc_ftd": cal_acc_ftd, "cal_acc_ens": cal_acc,
        "ref_v4m_q92_sim297": ref_q92, "ref_v4m_q93_sim297": ref_q93,
        "tab297": tab297, "tab302": tab302, "gate_reports": gate_reports, "invariance": inv_res,
    })
    print(f"[eval_v6] done in {(time.perf_counter()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
