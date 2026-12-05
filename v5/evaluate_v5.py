"""v5 evaluator: exact per-class Sim302 tables for every block & pre-declared fusion, optional ORACLE teacher views,
CSV export, and the shuffle / 50%-subset invariance audit.

ORACLE views (`--oracle nano,base`) score the REAL frozen ConvNeXt teacher (15M / 88M: NON-COMPLIANT, diagnosis only)
as the second view. They answer "how much could a perfect distilled FDV branch add on top of S_v4?" and are never
written to weights/ or used for submission CSVs.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from config import DEFAULT_CACHE_DIR, DEFAULT_DATA_DIR, DEFAULT_OUTPUTS_DIR, DEFAULT_WEIGHTS_DIR, KNOWN_CLASSES
from ood_scoring import simulate_per_class_uk, smoothed_val_quantile
from v5.common import get_device, load_feats, load_test_bundle, load_train_bundle, save_feats, write_json
from v5.extract import extract_teacher
from v5.gpu_data import GpuImageBank
from v5.ood_v5 import fit_v5
from v5.predict_v5 import load_run, predict_arrays, tau_for, to_labels

QS = (0.89, 0.90, 0.91, 0.92, 0.93, 0.94, 0.95)
PIS = (0.288, 0.297, 0.302)  # plausible test unknown prevalences (0.297 pinned by LB anchor, 0.302 by the simulator)


def oracle_feats(name: str, data_dir: Path, cache_dir: Path, dev: torch.device, n_views: int) -> dict[str, dict[str, np.ndarray]]:
    from v5.teachers import download_teacher, load_teacher  # oracle diagnosis only (non-compliant); lazy import
    p = cache_dir / "teacher_feats" / f"{name}_v{n_views}.npz"
    if p.is_file():
        with np.load(p) as d:
            return {s: {"emb_final": d[f"{s}_f"], "emb_ctr": d[f"{s}_c"]} for s in ("train", "test")}
    download_teacher(name)
    t = load_teacher(name, dev)
    out = {}
    for split, loader in (("train", load_train_bundle), ("test", load_test_bundle)):
        imgs = loader(data_dir, cache_dir)["images"]
        bank = GpuImageBank(imgs, dev)
        t0 = time.perf_counter()
        out[split] = extract_teacher(t, bank, np.arange(len(imgs)), n_views=n_views)
        print(f"[oracle:{name}] {split} {len(imgs)} imgs x{n_views} views in {time.perf_counter()-t0:.0f}s", flush=True)
        del bank
        torch.cuda.empty_cache()
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, **{f"{s}_{tag}": v[k] for s, v in out.items() for k, tag in (("emb_final", "f"), ("emb_ctr", "c"))})
    return out


def sim_table(va_y, va_pred, te_pred, va_blocks, te_blocks, names) -> dict[str, dict]:
    res = {}
    for n in names:
        row = {}
        for q in QS:
            s = simulate_per_class_uk(va_y, va_pred, va_blocks[n], te_pred, te_blocks[n], q, 0.302)
            grid = float(np.mean([s["score"] if pi == 0.302 else
                                  simulate_per_class_uk(va_y, va_pred, va_blocks[n], te_pred, te_blocks[n], q, pi)["score"]
                                  for pi in PIS]))
            row[f"q{int(round(q*100))}"] = {"sim302": s["score"], "grid": grid, "U": s["U"], "K": s["K"],
                                            "unk": s["test_unk_rate"], "val_fpr_pct": s["val_fpr_pct"]}
        best_q = max(row, key=lambda k: row[k]["sim302"])
        res[n] = {"by_q": row, "best_q": best_q, "best": row[best_q]["sim302"],
                  "mean_q90_94": float(np.mean([row[f"q{q}"]["sim302"] for q in (90, 91, 92, 93, 94)])),
                  "mean_q90_94_grid": float(np.mean([row[f"q{q}"]["grid"] for q in (90, 91, 92, 93, 94)]))}
    return res


def print_table(title: str, tab: dict[str, dict]) -> None:
    print(f"\n=== {title} (exact per-class Sim302, pi=0.302) ===")
    hdr = " | ".join(f"q{int(round(q*100))}" .rjust(6) for q in QS)
    print(f"  {'block / fusion':22s} | {hdr} | mean90-94 | best")
    for n, r in tab.items():
        vals = " | ".join(f"{r['by_q'][f'q{int(round(q*100))}']['sim302']:.4f}" for q in QS)
        print(f"  {n:22s} | {vals} |   {r['mean_q90_94']:.4f}  | {r['best']:.4f}@{r['best_q']}")


def invariance_audit(net, scorer, meta, T, dev, full_scores: np.ndarray, fusion: str) -> dict:
    rng = np.random.default_rng(123)
    sub = np.sort(rng.choice(len(T["ids"]), size=min(256, len(T["ids"])), replace=False))
    shuf = rng.permutation(sub)
    half = shuf[: len(shuf) // 2]
    tau = tau_for(meta, fusion, None)
    out = {}
    for tag, idx, bs in (("shuffled_256_bs32", shuf, 32), ("subset_128_bs16", half, 16)):
        _, blocks, preds = predict_arrays(net, scorer, meta, np.ascontiguousarray(T["images"][idx]), T["astro"][idx], dev, batch_size=bs)
        d = np.abs(blocks[fusion] - full_scores[idx])
        same = bool(np.all((blocks[fusion] > tau) == (full_scores[idx] > tau)))
        out[tag] = {"label_match": same, "med_abs_diff": float(np.median(d)), "max_abs_diff": float(d.max())}
        print(f"  [invariance] {tag}: decision match={same} med|d|={np.median(d):.2e} max|d|={d.max():.2e}", flush=True)
    out["pass"] = all(v["label_match"] and v["med_abs_diff"] < 1e-4 for v in out.values() if isinstance(v, dict))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--oracle", default="", help="comma list of teachers for the NON-COMPLIANT oracle diagnosis, e.g. nano,base")
    p.add_argument("--oracle-views", type=int, default=8)
    p.add_argument("--export-csvs", action="store_true")
    p.add_argument("--invariance", action="store_true")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS_DIR)
    p.add_argument("--outputs-dir", type=Path, default=DEFAULT_OUTPUTS_DIR)
    p.add_argument("--submissions-dir", type=Path, default=Path("submissions"))
    p.add_argument("--tag", default="", help="writes results_<tag>.json instead of results.json (extra diagnostics)")
    a = p.parse_args()
    dev = get_device()
    t0 = time.perf_counter()

    net, scorer, meta, total = load_run(a.run, a.weights_dir, dev)
    views = list(meta["views"])
    fe, ex = load_feats(a.outputs_dir / a.run / "feats_trva.npz")
    tr = {k[3:]: v for k, v in fe.items() if k.startswith("tr_")}
    va = {k[3:]: v for k, v in fe.items() if k.startswith("va_")}
    y_va = ex["y_va"]
    va_pred = va["T"]["logits"].argmax(-1)

    T = load_test_bundle(a.data_dir, a.cache_dir)
    te, te_blocks, te_pred = predict_arrays(net, scorer, meta, T["images"], T["astro"], dev)
    save_feats(a.outputs_dir / a.run / "feats_test.npz", {f"te_{v}": d for v, d in te.items()})  # lets select_final run CPU-only
    va_blocks = scorer.blocks(va, ex["va_astro"])
    print(f"[eval_v5] {a.run}: {total:,} elems | views={views} | test extraction+scoring {time.perf_counter()-t0:.0f}s", flush=True)

    names = [n for n in va_blocks if n.startswith(("B_", "S_"))]
    tab = sim_table(y_va, va_pred, te_pred, va_blocks, te_blocks, names)
    print_table(f"{a.run} (compliant)", tab)

    oracle_tab: dict[str, dict] = {}
    if a.oracle:
        ors = [s.strip() for s in a.oracle.split(",") if s.strip()]
        tr_o, va_o, te_o = dict(tr), dict(va), dict(te)
        B = load_train_bundle(a.data_dir, a.cache_dir)
        for n in ors:
            of = oracle_feats(n, a.data_dir, a.cache_dir, dev, a.oracle_views)
            v = f"or{n}"
            tr_o[v] = {k: x[B["tr_idx"]] for k, x in of["train"].items()}
            va_o[v] = {k: x[B["va_idx"]] for k, x in of["train"].items()}
            te_o[v] = of["test"]
        o_views = views + [f"or{n}" for n in ors]
        sc_o, va_bo = fit_v5(tr_o, va_o, ex["tr_astro"], ex["va_astro"], ex["y_tr"], y_va, o_views)
        te_bo = sc_o.blocks(te_o, T["astro"])
        o_names = [n for n in va_bo if n.startswith(("B_or", "S_or"))]
        oracle_tab = sim_table(y_va, va_pred, te_pred, va_bo, te_bo, o_names)
        print_table("ORACLE second views (NON-COMPLIANT diagnosis)", oracle_tab)

    compliant_fusions = [n for n in tab if n.startswith("S_")]
    best_f = max(compliant_fusions, key=lambda n: tab[n]["mean_q90_94_grid"])
    print(f"\n[eval_v5] best compliant fusion by mean Sim302 over q90..94: {best_f} "
          f"(mean={tab[best_f]['mean_q90_94']:.4f}, peak={tab[best_f]['best']:.4f}@{tab[best_f]['best_q']}) "
          f"| S_v4 mean={tab['S_v4']['mean_q90_94']:.4f}")

    if a.export_csvs:
        od = a.submissions_dir / a.run
        od.mkdir(parents=True, exist_ok=True)
        for f in sorted({"S_v4", best_f, meta["active_fusion"]}):
            for q in (0.90, 0.91, 0.92, 0.93, 0.94):
                tau = tau_for(meta, f, q)
                pd.DataFrame({"id": T["ids"], "label": to_labels(te_pred, te_blocks[f], tau)}).to_csv(
                    od / f"{a.run}_{f}_q{int(round(q*100))}.csv", index=False)
        print(f"[eval_v5] CSVs -> {od}")

    inv = {}
    if a.invariance:
        inv = invariance_audit(net, scorer, meta, T, dev, te_blocks[meta["active_fusion"]], meta["active_fusion"])

    cls_counts = {c: int(np.sum(te_pred == i)) for i, c in enumerate(KNOWN_CLASSES)}
    res_name = f"results_{a.tag}.json" if a.tag else "results.json"
    write_json(a.outputs_dir / a.run / res_name, {
        "run": a.run, "elements": total, "views": views, "active_fusion": meta["active_fusion"],
        "val_acc_8xd4": float(np.mean(va_pred == y_va)), "best_fusion": best_f,
        "best_fusion_mean_q90_94": tab[best_f]["mean_q90_94"], "best_fusion_grid": tab[best_f]["mean_q90_94_grid"],
        "val_acc_T_8xd4": float(np.mean(va_pred == y_va)), "best_fusion_peak": tab[best_f]["best"],
        "best_fusion_peak_q": tab[best_f]["best_q"], "S_v4_mean_q90_94": tab["S_v4"]["mean_q90_94"],
        "S_v4_peak": tab["S_v4"]["best"], "test_closed_pred_counts": cls_counts,
        "compliant": tab, "oracle": oracle_tab, "invariance": inv,
    })
    print(f"[eval_v5] done in {(time.perf_counter()-t0)/60:.1f} min -> {a.outputs_dir / a.run / res_name}")


if __name__ == "__main__":
    main()
