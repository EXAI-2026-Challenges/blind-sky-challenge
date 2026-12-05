"""Deep data analysis toolkit for finding general, per-sample OOD cues on top of a trained v5 run.

Used by notebooks/analysis_v6.ipynb; follows agents/DATA_ANALYSIS_PLAN.md.

Rules enforced here:
  * every candidate cue is FITTED on train (or calibrated on val) only and is computable per sample;
  * test data is used for DIAGNOSIS only (unlabeled clustering, counting, pseudo-unknown audit), never to fit a cue.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, spearmanr
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor
import torch
import torch.nn.functional as F

from config import KNOWN_CLASSES
from ood_scoring import RankProbitCalibrator, _fixed_shrink_precision, _l2_normalize, fit_temperature, simulate_per_class_uk, softmax_np
from v5.common import load_feats, load_test_bundle, load_train_bundle, save_feats
from v5.gpu_data import GpuImageBank, d4_views, eval_prep, seq_batches
from v5.ood_v5 import fit_v5
from v5.predict_v5 import load_run, predict_arrays, tau_for

PI = 0.302
QS = (0.90, 0.91, 0.92, 0.93, 0.94)
ASTRO_NAMES: list[str] = [
    "sky_r", "sky_g", "sky_b", "sky_mad", "peak_snr", "log_tot_r", "log_tot_g", "log_tot_b",
    "core_rg", "core_gb", "core_rb", "out_rg", "out_gb", "out_rb", "color_grad_rb",
    "r20", "r50", "r80", "conc", "asym180", "asym90", "smoothness", "gini", "m20",
    "axis_ratio", "eccentricity", "log_semi_major", "centroid_offset", "radial_kurt",
    *[f"ann{i}" for i in range(6)], *[f"fourier_m{i}" for i in range(1, 5)], "clump_frac",
    "al_0", "al_3", "al_5", "al_8", "chir_l3", "chir_l5", "chir_l8", "chiral_ratio_l", "chiral_ratio_b",
    "ab_3", "ab_5", "chir_b3", "chir_b5", "chir_b8",
    "a2_in", "a2_mid", "a2_out", "twist_in_mid", "twist_mid_out", "twist_in_out", "a2_ratio_mid_in", "a2_ratio_out_mid",
    "az_rough_l", "az_rough_r", "az_rough_b", "az_rough_grad", "az_rough_b_over_r", "hp_l", "hp_r", "hp_g", "hp_b", "hp_b_over_r",
    "bar_rb", "bar_gb", "mid_rb", "mid_gb", "outer_rb", "bar_vs_mid_rb",
    "minor_trough_depth", "minor_trough_b", "minor_reddening", "a4_disky", "b4_skew", "outer_m1", "outer_m3", "s_warp",
    "sec_peak_ratio", "sec_peak_radius",
]
assert len(ASTRO_NAMES) == 88
KEY_PHYS = ["axis_ratio", "conc", "asym180", "smoothness", "clump_frac", "out_rb", "color_grad_rb", "al_3", "a2_mid",
            "az_rough_l", "bar_rb", "minor_trough_depth", "s_warp", "sec_peak_ratio", "r50"]


# ---------------------------------------------------------------------------
# Context
# ---------------------------------------------------------------------------

@dataclass
class Ctx:
    run: str
    fusion: str
    q: float
    tau: float
    meta: dict
    scorer: Any
    net: Any
    device: torch.device
    tr: dict
    va: dict
    te: dict
    y_tr: np.ndarray
    y_va: np.ndarray
    astro_tr: np.ndarray
    astro_va: np.ndarray
    astro_te: np.ndarray
    va_raw: dict
    te_raw: dict
    va_blocks: dict
    te_blocks: dict
    z_va: np.ndarray
    z_te: np.ndarray
    pred_va: np.ndarray
    pred_te: np.ndarray
    tr_idx: np.ndarray
    va_idx: np.ndarray
    train_images: np.ndarray
    test_images: np.ndarray
    test_ids: np.ndarray
    extra: dict = field(default_factory=dict)

    @property
    def views(self) -> list[str]:
        return list(self.meta["views"])


def pick_run(outputs_dir: Path = Path("outputs")) -> str:
    lb = outputs_dir / "leaderboard_v5.csv"
    if lb.is_file():
        df = pd.read_csv(lb)
        df = df[~df["run"].str.contains(r"\[|smoke", regex=True)]
        if len(df):
            return str(df.sort_values("best_mean90_94", ascending=False)["run"].iloc[0])
    runs = sorted(p.parent.name for p in outputs_dir.glob("*/results.json"))
    if not runs:
        raise FileNotFoundError("no evaluated run in outputs/ - restore a previous session first")
    return runs[-1]


def load_context(run: str | None = None, fusion: str | None = None, q: float | None = None,
                 data_dir: Path = Path("data"), cache_dir: Path = Path("cache"), weights_dir: Path = Path("weights"),
                 outputs_dir: Path = Path("outputs"), device: torch.device | None = None) -> Ctx:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = run or pick_run(outputs_dir)
    res_p = outputs_dir / run / "results.json"
    res = json.loads(res_p.read_text()) if res_p.is_file() else {}
    net, scorer, meta, _ = load_run(run, weights_dir, device)
    fusion = fusion or res.get("best_fusion") or meta["active_fusion"]
    if q is None:
        q = float(res["best_fusion_peak_q"][1:]) / 100.0 if "best_fusion_peak_q" in res else 0.92
    fe, ex = load_feats(outputs_dir / run / "feats_trva.npz")
    tr = {k[3:]: v for k, v in fe.items() if k.startswith("tr_")}
    va = {k[3:]: v for k, v in fe.items() if k.startswith("va_")}
    B = load_train_bundle(data_dir, cache_dir)
    T = load_test_bundle(data_dir, cache_dir)
    te_p = outputs_dir / run / "feats_test.npz"
    if te_p.is_file():
        fe_t, _ = load_feats(te_p)
        te = {k[3:]: v for k, v in fe_t.items()}
    else:
        te, _, _ = predict_arrays(net, scorer, meta, T["images"], T["astro"], device)
        save_feats(te_p, {f"te_{v}": d for v, d in te.items()})
    va_raw = scorer.raw_scores(va, ex["va_astro"])
    te_raw = scorer.raw_scores(te, T["astro"])
    cal = scorer.calibrators
    from v5.ood_v5 import make_blocks
    va_blocks = make_blocks({k: cal[k].transform(v) for k, v in va_raw.items()}, scorer.views)
    te_blocks = make_blocks({k: cal[k].transform(v) for k, v in te_raw.items()}, scorer.views)
    tau = tau_for(meta, fusion, q)
    ctx = Ctx(run, fusion, q, tau, meta, scorer, net, device, tr, va, te, ex["y_tr"], ex["y_va"],
              ex["tr_astro"], ex["va_astro"], T["astro"], va_raw, te_raw, va_blocks, te_blocks,
              va_blocks[fusion], te_blocks[fusion], va["T"]["logits"].argmax(-1), te["T"]["logits"].argmax(-1),
              B["tr_idx"], B["va_idx"], B["images"], T["images"], T["ids"])
    print(f"[analysis] run={run} fusion={fusion} q={q:.2f} tau={tau:+.4f} | val={len(ctx.y_va)} test={len(ctx.z_te)} "
          f"| test unk rate={np.mean(ctx.z_te > tau):.3f} | views={ctx.views}")
    return ctx


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

def sim(ctx: Ctx, va_s: np.ndarray, te_s: np.ndarray, q: float | None = None) -> dict:
    return simulate_per_class_uk(ctx.y_va, ctx.pred_va, va_s, ctx.pred_te, te_s, q or ctx.q, PI)


def sim_mean(ctx: Ctx, va_s: np.ndarray, te_s: np.ndarray) -> float:
    return float(np.mean([sim(ctx, va_s, te_s, q)["score"] for q in QS]))


def scaled_astro(ctx: Ctx, which: str) -> np.ndarray:
    a = {"tr": ctx.astro_tr, "va": ctx.astro_va, "te": ctx.astro_te}[which]
    return ctx.scorer.astro_scaler.transform(a).astype(np.float64)


def contact_sheet(images: np.ndarray, idx, titles=None, ncol: int = 8, size: float = 1.7, title: str = ""):
    import matplotlib.pyplot as plt
    idx = list(idx)
    if not idx:
        print(f"(empty sheet: {title})")
        return None
    nrow = int(np.ceil(len(idx) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * size, nrow * size * 1.08))
    axes = np.atleast_1d(axes).ravel()
    for a in axes:
        a.axis("off")
    for k, i in enumerate(idx):
        axes[k].imshow(images[i])
        if titles is not None:
            axes[k].set_title(str(titles[k]), fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Phase 1: error anatomy
# ---------------------------------------------------------------------------

def loss_decomposition(ctx: Ctx) -> pd.DataFrame:
    s = sim(ctx, ctx.z_va, ctx.z_te)
    tp_u = max(s["test_unk_rate"] - (1 - PI) * s["fpr"], 0.0)
    acc_m = ctx.z_va <= ctx.tau
    rows = {
        "Sim302 (U x K)": s["score"], "U = F1(unknown)": s["U"], "K = macro-F1(known)": s["K"],
        "est. unknown recall": tp_u / PI, "est. unknown precision": tp_u / max(s["test_unk_rate"], 1e-9),
        "val FPR (knowns flagged)": s["fpr"], "test flagged rate": s["test_unk_rate"],
        "val acc among accepted knowns": float(np.mean(ctx.pred_va[acc_m] == ctx.y_va[acc_m])),
        "gap from imperfect U: (1-U)K": (1 - s["U"]) * s["K"], "gap from imperfect K: U(1-K)": s["U"] * (1 - s["K"]),
    }
    for c, f1 in zip(KNOWN_CLASSES, s["per_class_f1"]):
        rows[f"F1 {c}"] = f1
    for c, f in zip(KNOWN_CLASSES, s["val_fpr_pct"]):
        rows[f"val FPR% {c}"] = f
    return pd.DataFrame({"value": rows}).round(4)


def absorption(ctx: Ctx, band: float = 0.5) -> pd.DataFrame:
    n = len(ctx.z_te)
    acc_te = ctx.z_te <= ctx.tau
    acc_va = ctx.z_va <= ctx.tau
    p_c = (1 - PI) / len(KNOWN_CLASSES)
    rows = []
    for c, name in enumerate(KNOWN_CLASSES):
        exp_id = sum(p_c * np.mean((ctx.pred_va[ctx.y_va == j] == c) & acc_va[ctx.y_va == j]) for j in range(len(KNOWN_CLASSES)))
        obs = np.mean((ctx.pred_te == c) & acc_te)
        rows.append({
            "class": name, "accepted_test": int(round(obs * n)), "expected_known_accepted": int(round(exp_id * n)),
            "est_absorbed_unknowns": int(round(max(obs - exp_id, 0) * n)),
            f"in_band_below_tau({band})": int(np.sum((ctx.pred_te == c) & (ctx.z_te <= ctx.tau) & (ctx.z_te > ctx.tau - band))),
            "flagged_test": int(np.sum((ctx.pred_te == c) & ~acc_te)),
        })
    return pd.DataFrame(rows)


def borderline(ctx: Ctx, width: float = 0.5) -> np.ndarray:
    return np.where(np.abs(ctx.z_te - ctx.tau) <= width)[0]


def val_false_alarms(ctx: Ctx) -> np.ndarray:
    fa = np.where(ctx.z_va > ctx.tau)[0]
    return fa[np.argsort(-ctx.z_va[fa])]


def _cluster_space(ctx: Ctx, idx_fit: np.ndarray, n_pc: int = 32, astro_w: float = 0.7):
    parts = []
    tfs = []
    for v in ["T"] + ctx.views:
        x = _l2_normalize(ctx.te[v]["emb_final"].astype(np.float64) - ctx.tr[v]["emb_final"].mean(0))
        k = min(n_pc, len(idx_fit) - 1, x.shape[1])
        pca = PCA(k, random_state=0).fit(x[idx_fit])
        z = pca.transform(x)
        sc = np.sqrt(np.sum(np.var(z[idx_fit], axis=0))) + 1e-9
        parts.append(z / sc)
        tfs.append((v, pca, sc))
    a = scaled_astro(ctx, "te")
    parts.append(astro_w * a / (np.sqrt(np.sum(np.var(a[idx_fit], axis=0))) + 1e-9))
    return np.concatenate(parts, 1)


def cluster_unknowns(ctx: Ctx, z_min: float = 1.0, k: int | None = None, k_range=range(4, 11), seed: int = 0) -> dict:
    """Unlabeled clustering of HIGH-CONFIDENCE test unknowns (diagnosis only) in [T (+M) + astro] space."""
    sel = np.where(ctx.z_te > ctx.tau + z_min)[0]
    X = _cluster_space(ctx, sel)
    Xs = X[sel]
    sil = {}
    if k is None:
        for kk in k_range:
            if kk >= len(sel):
                break
            lab = KMeans(kk, n_init=10, random_state=seed).fit_predict(Xs)
            sil[kk] = float(silhouette_score(Xs, lab, metric="cosine"))
        k = max(sil, key=sil.get) if sil else 2
    km = KMeans(k, n_init=10, random_state=seed).fit(Xs)
    d_own = np.linalg.norm(Xs - km.cluster_centers_[km.labels_], axis=1)
    radius = np.array([np.quantile(d_own[km.labels_ == c], 0.9) if np.any(km.labels_ == c) else 0.0 for c in range(k)])
    # assign every test image to its nearest family if inside that family's p90 radius (else -1)
    d_all = np.linalg.norm(X[:, None, :] - km.cluster_centers_[None], axis=2)
    near = d_all.argmin(1)
    fam_all = np.where(d_all[np.arange(len(X)), near] <= radius[near], near, -1)
    fam_all[sel] = km.labels_
    print(f"[cluster] {len(sel)} high-confidence unknowns (z > tau+{z_min}) -> K={k} | silhouette by K: "
          + ", ".join(f"{a}:{b:.3f}" for a, b in sil.items()))
    return {"sel": sel, "labels": km.labels_, "k": k, "silhouette": sil, "fam_all": fam_all, "z_min": z_min}


def cluster_summary(ctx: Ctx, cl: dict, top_d: int = 5) -> pd.DataFrame:
    a_te, a_tr = scaled_astro(ctx, "te"), scaled_astro(ctx, "tr")
    rows = []
    for c in range(cl["k"]):
        m = cl["sel"][cl["labels"] == c]
        pc = np.bincount(ctx.pred_te[m], minlength=len(KNOWN_CLASSES))
        dom = int(pc.argmax())
        ref = a_tr[ctx.y_tr == dom]
        d = (a_te[m].mean(0) - ref.mean(0)) / np.sqrt(0.5 * (a_te[m].var(0) + ref.var(0)) + 1e-9)
        order = np.argsort(-np.abs(d))[:top_d]
        row = {"family": c, "n": len(m), "share": round(len(m) / len(cl["sel"]), 3),
               "absorbing_class": KNOWN_CLASSES[dom],
               "pred_mix": " ".join(f"{KNOWN_CLASSES[i][:3]}:{pc[i]}" for i in np.argsort(-pc) if pc[i]),
               "median_z": round(float(np.median(ctx.z_te[m])), 2),
               f"top{top_d} d vs train {KNOWN_CLASSES[dom]}": ", ".join(f"{ASTRO_NAMES[j]}{d[j]:+.2f}" for j in order)}
        row.update({f"med_{n}": round(float(np.median(a_te[m][:, ASTRO_NAMES.index(n)])), 2) for n in KEY_PHYS[:8]})
        rows.append(row)
    return pd.DataFrame(rows)


def cluster_leak(ctx: Ctx, cl: dict, below: float = 1.0) -> pd.DataFrame:
    rows = []
    fam = cl["fam_all"]
    for c in range(cl["k"]):
        m = fam == c
        hi = np.sum(m & (ctx.z_te > ctx.tau + cl["z_min"]))
        mid = np.sum(m & (ctx.z_te > ctx.tau) & (ctx.z_te <= ctx.tau + cl["z_min"]))
        lo = np.sum(m & (ctx.z_te <= ctx.tau) & (ctx.z_te > ctx.tau - below))
        rows.append({"family": c, "confident(>tau+z_min)": int(hi), "flagged_near(tau..)": int(mid),
                     f"leaking(tau-{below}..tau)": int(lo), "leak_share": round(lo / max(hi + mid + lo, 1), 3)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Phase 2: audit set + cue evaluation
# ---------------------------------------------------------------------------

def build_audit(ctx: Ctx, cl: dict, hard_width: float = 1.0) -> dict:
    fam = cl["fam_all"]
    hard_unk = np.where((ctx.z_te > ctx.tau) & (ctx.z_te <= ctx.tau + cl["z_min"]) & (fam >= 0))[0]
    hard_known = np.where((ctx.z_va <= ctx.tau) & (ctx.z_va > ctx.tau - hard_width))[0]
    a = {"families": {c: cl["sel"][cl["labels"] == c] for c in range(cl["k"])}, "hard_unk": hard_unk, "hard_known": hard_known,
         "border": borderline(ctx)}
    print(f"[audit] pseudo-unknown families: { {c: len(v) for c, v in a['families'].items()} } | hard pseudo-unk={len(hard_unk)} "
          f"hard val-known={len(hard_known)} | NOTE ~{(1-PI)*0.08/max(np.mean(ctx.z_te > ctx.tau),1e-9):.0%} of flagged test are really knowns")
    return a


def _auc(neg: np.ndarray, pos: np.ndarray) -> float:
    if len(neg) < 2 or len(pos) < 2:
        return float("nan")
    return float(roc_auc_score(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos]))


def evaluate_cue(ctx: Ctx, audit: dict, name: str, va_raw: np.ndarray, te_raw: np.ndarray,
                 weights=(0.05, 0.10, 0.15)) -> dict:
    """va_raw / te_raw: HIGHER = more OOD. Calibrated with Rank-Probit on val (knowns) exactly like every bank signal."""
    cal = RankProbitCalibrator.fit(np.asarray(va_raw, np.float64))
    cv, ct = cal.transform(va_raw), cal.transform(te_raw)
    fam_auc = {c: _auc(cv, ct[ix]) for c, ix in audit["families"].items()}
    vals = [v for v in fam_auc.values() if np.isfinite(v)]
    hard = _auc(cv[audit["hard_known"]], ct[audit["hard_unk"]])
    r_va = float(spearmanr(cv, ctx.z_va)[0])
    r_bd = float(spearmanr(ct[audit["border"]], ctx.z_te[audit["border"]])[0]) if len(audit["border"]) > 3 else float("nan")
    base = sim_mean(ctx, ctx.z_va, ctx.z_te)
    d = {w: sim_mean(ctx, (1 - w) * ctx.z_va + w * cv, (1 - w) * ctx.z_te + w * ct) - base for w in weights}
    best_w = max(d, key=d.get)
    n_fam_ok = int(np.sum(np.asarray(vals) > 0.65))
    out = {"cue": name, "auc_mean_fam": round(float(np.mean(vals)), 3) if vals else np.nan,
           "auc_min_fam": round(float(np.min(vals)), 3) if vals else np.nan, "n_fam_auc>0.65": n_fam_ok,
           "auc_hard": round(hard, 3), "rho_val_vs_fused": round(r_va, 3), "rho_border_vs_fused": round(r_bd, 3),
           **{f"dSim@w{w:.2f}": round(v, 4) for w, v in d.items()}, "best_w": best_w,
           "PASS": bool((n_fam_ok >= 3 or hard > 0.65) and abs(r_va) < 0.6 and d[best_w] >= 0.003)}
    out["_cal"] = (cv, ct)
    return out


def cue_table(results: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in results])
    sort = [c for c in ("PASS", "dSim@w0.10") if c in df.columns]
    return df.sort_values(sort, ascending=False) if sort else df


def combine(ctx: Ctx, cues: list[dict], weights: list[float]) -> dict:
    """Fixed-weight additive fusion of accepted cues on top of the current fused score."""
    w0 = 1.0 - sum(weights)
    va = w0 * ctx.z_va + sum(w * c["_cal"][0] for c, w in zip(cues, weights))
    te = w0 * ctx.z_te + sum(w * c["_cal"][1] for c, w in zip(cues, weights))
    return {"by_q": {q: round(sim(ctx, va, te, q)["score"], 4) for q in QS}, "mean": round(sim_mean(ctx, va, te), 4),
            "base_mean": round(sim_mean(ctx, ctx.z_va, ctx.z_te), 4), "va": va, "te": te}


# ---------------------------------------------------------------------------
# Phase 3: nuisance factors (things that should NOT drive the score)
# ---------------------------------------------------------------------------

_YY, _XX = np.mgrid[0:256, 0:256].astype(np.float32)
_RR = np.hypot(_YY - 127.5, _XX - 127.5)
_BORDER = _RR >= 112
_FRAME = (_YY < 10) | (_YY >= 246) | (_XX < 10) | (_XX >= 246)


def _nuisance_one(img: np.ndarray) -> list[float]:
    g = img.astype(np.float32).mean(-1)
    sky = float(np.median(g[_BORDER]))
    mad = float(np.median(np.abs(g[_BORDER] - sky))) * 1.4826 + 0.5
    res = cv2.GaussianBlur(g - sky, (5, 5), 1.0)
    pos = np.maximum(res, 0.0)
    tot = float(pos.sum()) + 1e-6
    mask = (res > 3.0 * mad).astype(np.uint8)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    main = int(lab[128, 128]) if lab[128, 128] > 0 else (int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1 if n > 1 else 0)
    n_pt = n_nb = 0
    for i in range(1, n):
        if i == main:
            continue
        area = stats[i, cv2.CC_STAT_AREA]
        r = float(np.hypot(cents[i][0] - 127.5, cents[i][1] - 127.5))
        if 4 <= area <= 120 and r > 40:
            n_pt += 1
        elif area > 120:
            n_nb += 1
    if main > 0:
        x0, y0, w, h, area_m = stats[main]
        trunc = float(x0 == 0 or y0 == 0 or x0 + w >= 256 or y0 + h >= 256)
        cx, cy = cents[main]
        off = float(np.hypot(cx - 127.5, cy - 127.5))
        main_frac = float(pos[lab == main].sum()) / tot
    else:
        trunc, off, main_frac, area_m = 0.0, 0.0, 0.0, 0
    corners = [np.median(g[:24, :24]), np.median(g[:24, -24:]), np.median(g[-24:, :24]), np.median(g[-24:, -24:])]
    outer_peak = float(res[_RR > 60].max()) / (float(res[_RR <= 20].max()) + 1e-3)
    rgb = img.astype(np.float32)
    w8 = pos[..., None] / tot
    color = float(np.log((np.sum(rgb[..., 0:1] * w8) + 1) / (np.sum(rgb[..., 2:3] * w8) + 1)))
    return [sky, mad, np.log1p(tot), float(np.log1p(area_m)), off, trunc, float(pos[_FRAME].sum()) / tot,
            float(n_pt), float(n_nb), main_frac, outer_peak, (max(corners) - min(corners)) / mad, color]


NUISANCE_COLS = ["sky_level", "sky_noise", "log_flux", "log_main_area", "centre_offset_px", "edge_truncated",
                 "frame_flux_frac", "n_point_sources", "n_neighbours", "main_flux_frac", "outer_peak_ratio",
                 "sky_gradient", "red_blue_color"]


def nuisance_features(images: np.ndarray, cache: Path | None = None, threads: int | None = None) -> pd.DataFrame:
    if cache is not None and cache.is_file():
        arr = np.load(cache)
        if arr.shape == (len(images), len(NUISANCE_COLS)):
            return pd.DataFrame(arr, columns=NUISANCE_COLS)
    with ThreadPoolExecutor(threads or os.cpu_count() or 4) as ex:
        arr = np.asarray(list(ex.map(_nuisance_one, (images[i] for i in range(len(images))), chunksize=64)), np.float32)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, arr)
    return pd.DataFrame(arr, columns=NUISANCE_COLS)


def nuisance_leaks(ctx: Ctx, nu_tr: pd.DataFrame, nu_va: pd.DataFrame, nu_te: pd.DataFrame) -> pd.DataFrame:
    conf_known = ctx.z_te < ctx.tau - 1.0
    rows = []
    for c in NUISANCE_COLS:
        v = nu_va[c].to_numpy()
        rho, p = spearmanr(v, ctx.z_va)
        q1, q3 = np.quantile(v, [0.25, 0.75])
        fa = ctx.z_va > ctx.tau
        rows.append({
            "nuisance": c, "rho(z, x) val-knowns": round(float(rho), 3), "p": float(p),
            "valFPR% bottom25": round(100 * float(fa[v <= q1].mean()), 1) if np.any(v <= q1) else np.nan,
            "valFPR% top25": round(100 * float(fa[v >= q3].mean()), 1) if np.any(v >= q3) else np.nan,
            "KS train-vs-test": round(float(ks_2samp(nu_tr[c], nu_te[c]).statistic), 3),
            "KS train-vs-test-confident-known": round(float(ks_2samp(nu_tr[c], nu_te[c][conf_known]).statistic), 3),
            "LEAK": abs(rho) > 0.15,
        })
    return pd.DataFrame(rows).sort_values("rho(z, x) val-knowns", key=np.abs, ascending=False)


def conditional_calibration(ctx: Ctx, nu_va: pd.DataFrame, nu_te: pd.DataFrame, cols: list[str],
                            k: int = 150, lams=(0.5, 1.0), seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """z_adj = z - lam * E[z | nuisance] with the expectation fitted on val KNOWNS (5-fold cross-fit for val itself)."""
    mu, sd = nu_va[cols].mean(), nu_va[cols].std() + 1e-9
    xv = ((nu_va[cols] - mu) / sd).to_numpy()
    xt = ((nu_te[cols] - mu) / sd).to_numpy()
    kk = min(k, len(xv) // 3)
    g_va = np.empty(len(xv))
    for tr_i, ho_i in KFold(5, shuffle=True, random_state=seed).split(xv):
        g_va[ho_i] = KNeighborsRegressor(kk, weights="distance").fit(xv[tr_i], ctx.z_va[tr_i]).predict(xv[ho_i])
    g_te = KNeighborsRegressor(kk, weights="distance").fit(xv, ctx.z_va).predict(xt)
    g_mean = float(g_va.mean())
    g_va -= g_mean
    g_te -= g_mean
    base = sim_mean(ctx, ctx.z_va, ctx.z_te)
    rows, best = [], {}
    for lam in lams:
        va, te = ctx.z_va - lam * g_va, ctx.z_te - lam * g_te
        m = sim_mean(ctx, va, te)
        rows.append({"cols": "+".join(cols), "lam": lam, "Sim_mean": round(m, 4), "dSim": round(m - base, 4),
                     "valFPR@tau(q)": round(float(np.mean(va > np.quantile(va, ctx.q))), 3)})
        if not best or m > best["Sim_mean"]:
            best = {"Sim_mean": m, "lam": lam, "va": va, "te": te, "g_va": g_va, "g_te": g_te}
    return pd.DataFrame(rows), best


# ---------------------------------------------------------------------------
# Phase 4: physics consistency cues (class-conditional, train-fitted)
# ---------------------------------------------------------------------------

def class_consistency_cues(ctx: Ctx, top_k: int = 8) -> dict:
    """Three train-fitted cues scored under the PREDICTED class:
      phys_narrow : RMS robust-z over the k features on which class c is tightest (its defining properties)
      phys_lacks  : one-sided "lacks class c's distinguishing traits" over the k most class-discriminative features
      phys_maha   : class-conditional shrinkage Mahalanobis on all 88 scaled features
    """
    a_tr, a_va, a_te = scaled_astro(ctx, "tr"), scaled_astro(ctx, "va"), scaled_astro(ctx, "te")
    y = ctx.y_tr
    med_all = np.median(a_tr, 0)
    mad_all = np.median(np.abs(a_tr - med_all), 0) * 1.4826 + 1e-6
    per = []
    for c in range(len(KNOWN_CLASSES)):
        x, xo = a_tr[y == c], a_tr[y != c]
        med = np.median(x, 0)
        mad = np.median(np.abs(x - med), 0) * 1.4826 + 1e-6
        narrow = np.argsort(mad / mad_all)[:top_k]
        d = (x.mean(0) - xo.mean(0)) / np.sqrt(0.5 * (x.var(0) + xo.var(0)) + 1e-9)
        disc = np.argsort(-np.abs(d))[:top_k]
        mu = x.mean(0)
        prec = _fixed_shrink_precision(x - mu, 0.2)
        per.append({"med": med, "mad": mad, "narrow": narrow, "disc": disc, "sign": np.sign(d), "mu": mu, "prec": prec})

    def _score(a: np.ndarray, pred: np.ndarray) -> dict[str, np.ndarray]:
        out = {k: np.empty(len(a)) for k in ("phys_narrow", "phys_lacks", "phys_maha")}
        for c in range(len(KNOWN_CLASSES)):
            m = pred == c
            if not np.any(m):
                continue
            p = per[c]
            z = (a[m] - p["med"]) / p["mad"]
            out["phys_narrow"][m] = np.sqrt(np.mean(np.clip(z[:, p["narrow"]], -10, 10) ** 2, 1))
            zl = -p["sign"][p["disc"]] * z[:, p["disc"]]
            out["phys_lacks"][m] = np.mean(np.clip(zl, 0, 10), 1)
            dd = a[m] - p["mu"]
            out["phys_maha"][m] = np.sqrt(np.maximum(np.sum((dd @ p["prec"]) * dd, 1), 0))
        return out

    sel = pd.DataFrame([{"class": KNOWN_CLASSES[c],
                         "defining (tightest)": ", ".join(ASTRO_NAMES[j] for j in per[c]["narrow"]),
                         "distinguishing (vs rest)": ", ".join(f"{ASTRO_NAMES[j]}{'+' if per[c]['sign'][j] > 0 else '-'}" for j in per[c]["disc"])}
                        for c in range(len(KNOWN_CLASSES))])
    return {"va": _score(a_va, ctx.pred_va), "te": _score(a_te, ctx.pred_te), "selection": sel}


# ---------------------------------------------------------------------------
# Phase 5: stability / consistency cues (GPU)
# ---------------------------------------------------------------------------

def _zoom(x: torch.Tensor, s: float) -> torch.Tensor:
    th = torch.zeros(x.shape[0], 2, 3, device=x.device)
    th[:, 0, 0] = th[:, 1, 1] = 1.0 / s
    grid = F.affine_grid(th, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bicubic", padding_mode="reflection", align_corners=False).clamp_(0, 1)


@torch.no_grad()
def stability_cues(ctx: Ctx, which: str, scales=(0.85, 1.15), bs: int = 64) -> dict[str, np.ndarray]:
    imgs = ctx.train_images[ctx.va_idx] if which == "va" else ctx.test_images
    bank = GpuImageBank(np.ascontiguousarray(imgs), ctx.device)
    net = ctx.net.eval()
    temp = fit_temperature(ctx.va["T"]["logits"], ctx.y_va)
    m_means = None
    if ctx.views:
        v = ctx.views[0]
        mu = ctx.tr[v]["emb_final"].mean(0)
        u = _l2_normalize(ctx.tr[v]["emb_final"] - mu)
        m_means = (mu, np.stack([u[ctx.y_tr == c].mean(0) for c in range(len(KNOWN_CLASSES))]))
    keys = ["d4_disp", "d4_flip", *[f"zoom{s}_cos" for s in scales], *[f"zoom{s}_flip" for s in scales]]
    acc: dict[str, list] = {k: [] for k in keys}
    lg_all, mem = [], []
    for bi in seq_batches(np.arange(len(imgs)), bs):
        x = eval_prep(bank.batch01(bi))
        embs, lgs = [], []
        for vw in d4_views(x):
            o = net.forward_multilayer(vw)
            embs.append(F.normalize(o["emb_final"], dim=1))
            lgs.append(o["logits"])
        E, L = torch.stack(embs), torch.stack(lgs)
        mE = F.normalize(E.mean(0), dim=1)
        pm = L.mean(0).argmax(1)
        acc["d4_disp"].append((1 - (E * mE).sum(-1)).mean(0).cpu().numpy())
        acc["d4_flip"].append((L.argmax(2) != pm).float().mean(0).cpu().numpy())
        for s in scales:
            o = net.forward_multilayer(_zoom(x, s))
            acc[f"zoom{s}_cos"].append((1 - (F.normalize(o["emb_final"], dim=1) * embs[0]).sum(1)).cpu().numpy())
            acc[f"zoom{s}_flip"].append((o["logits"].argmax(1) != pm).float().cpu().numpy())
        lg_all.append(L.mean(0).float().cpu().numpy())
        if m_means is not None:
            mem.append(net.forward_multilayer(x, branch=ctx.views[0])["emb_final"].float().cpu().numpy())
    out = {k: np.concatenate(v) for k, v in acc.items()}
    lg = np.concatenate(lg_all)
    p = softmax_np(lg, temp)
    out["neg_msp"] = -p.max(1)
    srt = np.sort(p, 1)
    out["neg_margin"] = -(srt[:, -1] - srt[:, -2])
    if m_means is not None:
        u = _l2_normalize(np.concatenate(mem) - m_means[0])
        sims = u @ m_means[1].T
        out["tm_disagree"] = (sims.argmax(1) != lg.argmax(1)).astype(np.float64) + 0.01 * (sims.max(1) - sims[np.arange(len(u)), lg.argmax(1)])
    del bank
    return out


# ---------------------------------------------------------------------------
# Phase 6: training-set hygiene
# ---------------------------------------------------------------------------

def label_margin_oof(ctx: Ctx, n_folds: int = 5, lam: float = 0.10, seed: int = 0) -> np.ndarray:
    """OOF (distance to own-label class mean) - (distance to nearest other class mean) in CL2N(T) space; >0 = suspicious."""
    x = _l2_normalize(ctx.tr["T"]["emb_final"].astype(np.float64) - ctx.tr["T"]["emb_final"].mean(0))
    y = ctx.y_tr
    margin = np.empty(len(x))
    for tr_i, ho_i in KFold(n_folds, shuffle=True, random_state=seed).split(x):
        means = np.stack([x[tr_i][y[tr_i] == c].mean(0) for c in range(len(KNOWN_CLASSES))])
        prec = _fixed_shrink_precision(x[tr_i] - means[y[tr_i]], lam)
        d = np.stack([np.sqrt(np.maximum(np.sum(((x[ho_i] - means[c]) @ prec) * (x[ho_i] - means[c]), 1), 0))
                      for c in range(len(KNOWN_CLASSES))], 1)
        own = d[np.arange(len(ho_i)), y[ho_i]]
        d[np.arange(len(ho_i)), y[ho_i]] = np.inf
        margin[ho_i] = own - d.min(1)
    return margin


def refit_without(ctx: Ctx, margin: np.ndarray, drop_fracs=(0.01, 0.02, 0.04)) -> pd.DataFrame:
    """Refit the BANK (detectors + calibrators; network untouched) without the most suspicious train images per class."""
    base = sim_mean(ctx, ctx.z_va, ctx.z_te)
    rows = [{"drop_frac": 0.0, "n_dropped": 0, "Sim_mean": round(base, 4), "dSim": 0.0}]
    for f in drop_fracs:
        keep = np.ones(len(margin), bool)
        for c in range(len(KNOWN_CLASSES)):
            ix = np.where(ctx.y_tr == c)[0]
            keep[ix[np.argsort(-margin[ix])[: int(round(f * len(ix)))]]] = False
        tr_k = {v: {k: a[keep] for k, a in d.items()} for v, d in ctx.tr.items()}
        sc, va_b = fit_v5(tr_k, ctx.va, ctx.astro_tr[keep], ctx.astro_va, ctx.y_tr[keep], ctx.y_va, ctx.views)
        te_b = sc.blocks(ctx.te, ctx.astro_te)
        m = sim_mean(ctx, va_b[ctx.fusion], te_b[ctx.fusion])
        rows.append({"drop_frac": f, "n_dropped": int((~keep).sum()), "Sim_mean": round(m, 4), "dSim": round(m - base, 4)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Phase 7: fusion structure
# ---------------------------------------------------------------------------

def block_correlations(ctx: Ctx, idx_te: np.ndarray | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    names = [n for n in ctx.va_blocks if n.startswith("B_")] + [ctx.fusion]
    cv = pd.DataFrame({n: ctx.va_blocks[n] for n in names}).corr("spearman").round(2)
    te = {n: ctx.te_blocks[n] if idx_te is None else ctx.te_blocks[n][idx_te] for n in names}
    return cv, pd.DataFrame(te).corr("spearman").round(2)


def block_standalone(ctx: Ctx) -> pd.DataFrame:
    rows = []
    for n in ctx.va_blocks:
        rows.append({"block": n, "Sim_mean(standalone)": round(sim_mean(ctx, ctx.va_blocks[n], ctx.te_blocks[n]), 4),
                     "rho_vs_fused(val)": round(float(spearmanr(ctx.va_blocks[n], ctx.z_va)[0]), 3)})
    return pd.DataFrame(rows).sort_values("Sim_mean(standalone)", ascending=False)
