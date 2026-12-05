"""v5 OOD engine: champion S_v4 on the T (FT) pass + a second "foundation" view (distilled FDV branch, or the
non-compliant oracle teacher for diagnosis).

Per second view `v` (all fitted strictly on train, Rank-Probit calibrated on held-out val, HIGHER = more OOD):
  B_v       : ReAct(q98) -> 5-signal Norm5 (CL2N/L2 shrink-Maha, PCA-256, centre PCA-256, ViM residual) on view v
  B_v_rev   : UNNORMALISED reverse drift  r = CL2N(phi_v) - W CL2N(phi_T)  (Ridge a=10) -> shrink-Maha (lam=0.10)
  B_v_xmod  : UNNORMALISED cross-modal residual  astro88 - W CL2N(phi_v)  -> shrink-Maha (lam=0.05)
Pre-declared fusions (fixed weights, NOT tuned on test):
  S_v_lite = 0.70 S_v4 + 0.15 B_v + 0.15 B_v_rev
  S_v_core = 0.55 S_v4 + 0.20 B_v + 0.25 B_v_rev
  S_v_xmod = 0.50 S_v4 + 0.15 B_v + 0.20 B_v_rev + 0.15 B_v_xmod
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file as load_np, save_file as save_np

from astro_features import AstroFeatureScaler
from config import KNOWN_CLASSES, OODConfig
from ood_scoring import (
    RankProbitCalibrator,
    V4MasterDetector,
    _fit_ridge,
    _fixed_shrink_precision,
    _l2_normalize,
    _Norm5Det,
    combine_blocks,
    fit_temperature,
    smoothed_val_quantile,
)

T_KEYS: tuple[str, ...] = ("emb_final", "emb_ctr", "hd_r1_std", "hd_a180_ch", "b5_r1", "b5_r2_std")
NORM5: tuple[str, ...] = ("cl2n_sh010", "l2_sh010", "cl2n_pca256", "ctr_cl2n_pca256", "vim_cl2n_k256")
FUSION_W: dict[str, dict[str, float]] = {
    "lite": {"S_v4": 0.70, "B": 0.15, "rev": 0.15, "xmod": 0.00},
    "core": {"S_v4": 0.55, "B": 0.20, "rev": 0.25, "xmod": 0.00},
    "xmod": {"S_v4": 0.50, "B": 0.15, "rev": 0.20, "xmod": 0.15},
}


def _unnorm_maha(r: np.ndarray, mu: np.ndarray, prec: np.ndarray) -> np.ndarray:
    d = r - mu[None, :]
    return np.sqrt(np.maximum(np.sum((d @ prec) * d, axis=1), 0.0))


class ViewDetector:
    def __init__(self, name: str, cfg: OODConfig = OODConfig()) -> None:
        self.name = name
        self.cfg = cfg

    def fit(self, vf: np.ndarray, vc: np.ndarray, t_emb: np.ndarray, astro_scaled: np.ndarray, y: np.ndarray) -> "ViewDetector":
        vf = np.asarray(vf, np.float64)
        vc = np.asarray(vc, np.float64)
        tf = np.asarray(t_emb, np.float64)
        self.c_hi_f = np.quantile(vf, self.cfg.react_q_hi, axis=0)
        self.c_hi_c = np.quantile(vc, self.cfg.react_q_hi, axis=0)
        k = min(self.cfg.pca_k, vf.shape[1] // 2)
        cfg_k = OODConfig(pca_k=k)
        self.norm5 = _Norm5Det(len(KNOWN_CLASSES), cfg_k, prefix=f"{self.name}_").fit(
            np.minimum(vf, self.c_hi_f), np.minimum(vc, self.c_hi_c), y)

        self.mu_v, self.mu_t = vf.mean(0), tf.mean(0)
        u_v = _l2_normalize(vf - self.mu_v)
        u_t = _l2_normalize(tf - self.mu_t)
        self.rev_xmu, self.rev_ymu, self.rev_w = _fit_ridge(u_t, u_v, alpha=self.cfg.rev_drift_ridge_alpha)
        r = u_v - ((u_t - self.rev_xmu) @ self.rev_w + self.rev_ymu)  # NEVER L2-normalise r
        self.rev_mu = r.mean(0)
        self.rev_prec = _fixed_shrink_precision(r - self.rev_mu, self.cfg.rev_drift_maha_lam)

        xa = np.asarray(astro_scaled, np.float64)
        self.x_xmu, self.x_ymu, self.x_w = _fit_ridge(u_v, xa, alpha=self.cfg.xmod_ridge_alpha)
        rx = xa - ((u_v - self.x_xmu) @ self.x_w + self.x_ymu)
        self.x_mu = rx.mean(0)
        self.x_prec = _fixed_shrink_precision(rx - self.x_mu, self.cfg.xmod_maha_lam)
        return self

    def score(self, vf: np.ndarray, vc: np.ndarray, t_emb: np.ndarray, astro_scaled: np.ndarray) -> dict[str, np.ndarray]:
        vf = np.asarray(vf, np.float64)
        vc = np.asarray(vc, np.float64)
        out = self.norm5.score(np.minimum(vf, self.c_hi_f), np.minimum(vc, self.c_hi_c))
        u_v = _l2_normalize(vf - self.mu_v)
        u_t = _l2_normalize(np.asarray(t_emb, np.float64) - self.mu_t)
        r = u_v - ((u_t - self.rev_xmu) @ self.rev_w + self.rev_ymu)
        out[f"{self.name}_rev"] = _unnorm_maha(r, self.rev_mu, self.rev_prec)
        xa = np.asarray(astro_scaled, np.float64)
        rx = xa - ((u_v - self.x_xmu) @ self.x_w + self.x_ymu)
        out[f"{self.name}_xmod"] = _unnorm_maha(rx, self.x_mu, self.x_prec)
        return out


def make_blocks(cal: dict[str, np.ndarray], views: list[str]) -> dict[str, np.ndarray]:
    out = combine_blocks(cal, is_dual=False)
    for v in views:
        b = np.mean([cal[f"{v}_{s}"] for s in NORM5], axis=0)
        out[f"B_{v}"] = b
        out[f"B_{v}_rev"] = cal[f"{v}_rev"]
        out[f"B_{v}_xmod"] = cal[f"{v}_xmod"]
        for fname, w in FUSION_W.items():
            out[f"S_{v}_{fname}"] = (w["S_v4"] * out["S_v4"] + w["B"] * b + w["rev"] * cal[f"{v}_rev"]
                                     + w["xmod"] * cal[f"{v}_xmod"])
    return out


class V5Scorer:
    """Fitted detectors + calibrators. Built either from fresh features (training) or from a saved bank (inference)."""

    def __init__(self, cfg: OODConfig = OODConfig()) -> None:
        self.cfg = cfg
        self.views: list[str] = []
        self.view_dets: dict[str, ViewDetector] = {}
        self.calibrators: dict[str, RankProbitCalibrator] = {}

    def fit_detectors(self, tr: dict[str, dict[str, np.ndarray]], tr_astro: np.ndarray, y_tr: np.ndarray,
                      views: list[str], astro_scaler: AstroFeatureScaler | None = None) -> "V5Scorer":
        self.astro_scaler = astro_scaler if astro_scaler is not None else AstroFeatureScaler.fit(tr_astro)
        self.v4 = V4MasterDetector(len(KNOWN_CLASSES), self.cfg).fit(
            {k: tr["T"][k] for k in T_KEYS}, tr_astro, y_tr, astro_scaler=self.astro_scaler)
        xa = self.astro_scaler.transform(tr_astro)
        self.views = list(views)
        for v in self.views:
            self.view_dets[v] = ViewDetector(v, self.cfg).fit(tr[v]["emb_final"], tr[v]["emb_ctr"], tr["T"]["emb_final"], xa, y_tr)
        return self

    def raw_scores(self, feats: dict[str, dict[str, np.ndarray]], astro: np.ndarray) -> dict[str, np.ndarray]:
        raw = self.v4.score({k: feats["T"][k] for k in T_KEYS}, astro)
        xa = self.astro_scaler.transform(astro)
        for v in self.views:
            raw.update(self.view_dets[v].score(feats[v]["emb_final"], feats[v]["emb_ctr"], feats["T"]["emb_final"], xa))
        return raw

    def fit_calibrators(self, va_raw: dict[str, np.ndarray]) -> None:
        self.calibrators = {k: RankProbitCalibrator.fit(v) for k, v in va_raw.items()}

    def blocks(self, feats: dict[str, dict[str, np.ndarray]], astro: np.ndarray) -> dict[str, np.ndarray]:
        raw = self.raw_scores(feats, astro)
        cal = {k: self.calibrators[k].transform(v) for k, v in raw.items()}
        return make_blocks(cal, self.views)


def fit_v5(tr: dict, va: dict, tr_astro: np.ndarray, va_astro: np.ndarray, y_tr: np.ndarray, y_va: np.ndarray,
           views: list[str], cfg: OODConfig = OODConfig()) -> tuple[V5Scorer, dict[str, np.ndarray]]:
    sc = V5Scorer(cfg).fit_detectors(tr, tr_astro, y_tr, views)
    sc.fit_calibrators(sc.raw_scores(va, va_astro))
    return sc, sc.blocks(va, va_astro)


def save_bank(path: Path, scorer: V5Scorer, tr: dict, tr_astro: np.ndarray, y_tr: np.ndarray, va_blocks: dict[str, np.ndarray],
              va_logits: np.ndarray, y_va: np.ndarray, model_filename: str, run_name: str, active_fusion: str,
              cfg: OODConfig = OODConfig(), q: float | None = None, extra: dict[str, np.ndarray] | None = None,
              extra_meta: dict[str, str] | None = None) -> dict[str, float]:
    """extra: optional cue tensors (stored under `cue__*`); extra_meta: optional string metadata (e.g. {"post": json})."""
    q = float(cfg.default_id_quantile if q is None else q)
    t: dict[str, np.ndarray] = {f"train__T__{k}": tr["T"][k].astype(np.float32) for k in T_KEYS}
    for v in scorer.views:
        for k in ("emb_final", "emb_ctr"):
            t[f"train__{v}__{k}"] = tr[v][k].astype(np.float32)
    t["train_labels"] = np.asarray(y_tr, np.int64)
    t["train_astro"] = np.asarray(tr_astro, np.float32)
    for k, v in scorer.astro_scaler.to_tensors().items():
        t[f"astro_scaler__{k}"] = v
    for k, c in scorer.calibrators.items():
        t[f"cal__{k}__gx"], t[f"cal__{k}__gz"], t[f"cal__{k}__meta"] = c.grid_x, c.grid_z, c.to_meta_vec()
    taus = {f: smoothed_val_quantile(s, q) for f, s in va_blocks.items() if f.startswith("S_")}
    for f, sc in va_blocks.items():
        if f.startswith("S_"):
            t[f"va_fusion__{f}"] = np.asarray(sc, np.float64)  # lets predict recompute tau(q) for any q
    t["temperature"] = np.array([fit_temperature(va_logits, y_va)], np.float32)
    for k, v in (extra or {}).items():
        t[f"cue__{k}"] = np.asarray(v)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_np(t, str(path), metadata={
        "mode": "v5", "run_name": run_name, "model_filename": model_filename, "views": json.dumps(scorer.views),
        "active_fusion": active_fusion, "taus": json.dumps(taus), "default_q": str(q), **(extra_meta or {}),
    })
    return taus


def load_bank(path: Path, cfg: OODConfig = OODConfig()) -> tuple[V5Scorer, dict[str, Any]]:
    with safe_open(str(path), framework="numpy") as f:
        meta = dict(f.metadata() or {})
    raw = load_np(str(path))
    views = json.loads(meta["views"])
    tr: dict[str, dict[str, np.ndarray]] = {"T": {k: raw[f"train__T__{k}"] for k in T_KEYS}}
    for v in views:
        tr[v] = {k: raw[f"train__{v}__{k}"] for k in ("emb_final", "emb_ctr")}
    scaler = AstroFeatureScaler.from_tensors({k[len("astro_scaler__"):]: v for k, v in raw.items() if k.startswith("astro_scaler__")})
    sc = V5Scorer(cfg).fit_detectors(tr, raw["train_astro"], raw["train_labels"].astype(np.int64), views, astro_scaler=scaler)
    names = {k[len("cal__"):-len("__gx")] for k in raw if k.startswith("cal__") and k.endswith("__gx")}
    sc.calibrators = {n: RankProbitCalibrator.from_tensors(raw[f"cal__{n}__gx"], raw[f"cal__{n}__gz"], raw[f"cal__{n}__meta"]) for n in names}
    meta["taus"] = json.loads(meta["taus"])
    meta["views"] = views
    meta["post"] = json.loads(meta["post"]) if meta.get("post") else None
    meta["cue_tensors"] = {k[len("cue__"):]: v for k, v in raw.items() if k.startswith("cue__")}
    meta["phys_cal"] = None
    ct = meta["cue_tensors"]
    if "physcal__gx" in ct:
        meta["phys_cal"] = RankProbitCalibrator.from_tensors(ct["physcal__gx"], ct["physcal__gz"], ct["physcal__meta"])
    meta["va_fusions"] = {k[len("va_fusion__"):]: v for k, v in raw.items() if k.startswith("va_fusion__")}
    return sc, meta
