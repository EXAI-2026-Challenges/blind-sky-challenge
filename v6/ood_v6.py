"""v6 OOD engine & temperature-calibrated closed-set logit ensembling.

Preserves Pass T (zoobot_v1 S_v4) untouched, adds FT-distilled view `ftd` (with its own closed-set head!)
and optional conservative `fdv` view, all calibrated strictly on the untouched `cal_idx` (N=1,500) split.

Pre-declared fusions (fixed weights, ZERO test tuning):
  - S_v4        : Champion baseline on Pass T (0.50 B_react5 + 0.15 B_spatial4 + 0.15 B_xmod88 + 0.20 B_studt)
  - S_ftd_lite  : 0.75 S_v4 + 0.15 B_ftd + 0.10 B_ftd_rev
  - S_ftd_core  : 0.65 S_v4 + 0.20 B_ftd + 0.15 B_ftd_rev
  - S_ftd_pure  : 0.65 S_v4 + 0.35 B_ftd
  - S_dual_safe : 0.55 S_v4 + 0.20 B_ftd + 0.10 B_ftd_rev + 0.10 B_fdv + 0.05 B_fdv_rev  (when both ftd & fdv present)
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
    _Norm5Det,
    _fit_ridge,
    _fixed_shrink_precision,
    _l2_normalize,
    combine_blocks,
    fit_temperature,
    smoothed_val_quantile,
    softmax_np,
)

T_KEYS: tuple[str, ...] = ("emb_final", "emb_ctr", "hd_r1_std", "hd_a180_ch", "b5_r1", "b5_r2_std")
NORM5: tuple[str, ...] = ("cl2n_sh010", "l2_sh010", "cl2n_pca256", "ctr_cl2n_pca256", "vim_cl2n_k256")


def _unnorm_maha(r: np.ndarray, mu: np.ndarray, prec: np.ndarray) -> np.ndarray:
    d = r - mu[None, :]
    return np.sqrt(np.maximum(np.sum((d @ prec) * d, axis=1), 0.0))


class V6ViewDetector:
    """ReAct(q98) Norm5 + unnormalized reverse drift r = CL2N(phi_v) - W CL2N(phi_T) for a specialist branch."""

    def __init__(self, name: str, cfg: OODConfig = OODConfig()) -> None:
        self.name = name
        self.cfg = cfg

    def fit(self, vf: np.ndarray, vc: np.ndarray, t_emb: np.ndarray, y: np.ndarray) -> "V6ViewDetector":
        vf = np.asarray(vf, np.float64)
        vc = np.asarray(vc, np.float64)
        tf = np.asarray(t_emb, np.float64)
        self.c_hi_f = np.quantile(vf, self.cfg.react_q_hi, axis=0)
        self.c_hi_c = np.quantile(vc, self.cfg.react_q_hi, axis=0)
        k = min(self.cfg.pca_k, vf.shape[1] // 2)
        self.norm5 = _Norm5Det(len(KNOWN_CLASSES), OODConfig(pca_k=k), prefix=f"{self.name}_").fit(
            np.minimum(vf, self.c_hi_f), np.minimum(vc, self.c_hi_c), y
        )
        self.mu_v, self.mu_t = vf.mean(0), tf.mean(0)
        u_v = _l2_normalize(vf - self.mu_v)
        u_t = _l2_normalize(tf - self.mu_t)
        self.rev_xmu, self.rev_ymu, self.rev_w = _fit_ridge(u_t, u_v, alpha=self.cfg.rev_drift_ridge_alpha)
        r = u_v - ((u_t - self.rev_xmu) @ self.rev_w + self.rev_ymu)  # NEVER L2-normalize r!
        self.rev_mu = r.mean(0)
        self.rev_prec = _fixed_shrink_precision(r - self.rev_mu, self.cfg.rev_drift_maha_lam)
        return self

    def score(self, vf: np.ndarray, vc: np.ndarray, t_emb: np.ndarray) -> dict[str, np.ndarray]:
        vf = np.asarray(vf, np.float64)
        vc = np.asarray(vc, np.float64)
        out = self.norm5.score(np.minimum(vf, self.c_hi_f), np.minimum(vc, self.c_hi_c))
        u_v = _l2_normalize(vf - self.mu_v)
        u_t = _l2_normalize(np.asarray(t_emb, np.float64) - self.mu_t)
        r = u_v - ((u_t - self.rev_xmu) @ self.rev_w + self.rev_ymu)
        out[f"{self.name}_rev"] = _unnorm_maha(r, self.rev_mu, self.rev_prec)
        return out


def make_v6_blocks(cal: dict[str, np.ndarray], views: list[str]) -> dict[str, np.ndarray]:
    out = combine_blocks(cal, is_dual=False)
    for v in views:
        out[f"B_{v}"] = np.mean([cal[f"{v}_{s}"] for s in NORM5], axis=0)
        out[f"B_{v}_rev"] = cal[f"{v}_rev"]
    if "ftd" in views:
        out["S_ftd_lite"] = 0.75 * out["S_v4"] + 0.15 * out["B_ftd"] + 0.10 * out["B_ftd_rev"]
        out["S_ftd_core"] = 0.65 * out["S_v4"] + 0.20 * out["B_ftd"] + 0.15 * out["B_ftd_rev"]
        out["S_ftd_pure"] = 0.65 * out["S_v4"] + 0.35 * out["B_ftd"]
    if "ftd" in views and "fdv" in views:
        out["S_dual_safe"] = (
            0.55 * out["S_v4"]
            + 0.20 * out["B_ftd"]
            + 0.10 * out["B_ftd_rev"]
            + 0.10 * out["B_fdv"]
            + 0.05 * out["B_fdv_rev"]
        )
        out["S_dual_lite"] = (
            0.65 * out["S_v4"]
            + 0.15 * out["B_ftd"]
            + 0.10 * out["B_ftd_rev"]
            + 0.05 * out["B_fdv"]
            + 0.05 * out["B_fdv_rev"]
        )
    return out


class V6Scorer:
    def __init__(self, cfg: OODConfig = OODConfig()) -> None:
        self.cfg = cfg
        self.views: list[str] = []
        self.view_dets: dict[str, V6ViewDetector] = {}
        self.calibrators: dict[str, RankProbitCalibrator] = {}
        self.temps: dict[str, float] = {"T": 1.0}
        self.ftd_logit_w: float = 0.0

    def fit_detectors(
        self,
        tr: dict[str, dict[str, np.ndarray]],
        tr_astro: np.ndarray,
        y_tr: np.ndarray,
        views: list[str],
        astro_scaler: AstroFeatureScaler | None = None,
    ) -> "V6Scorer":
        self.astro_scaler = astro_scaler if astro_scaler is not None else AstroFeatureScaler.fit(tr_astro)
        self.v4 = V4MasterDetector(len(KNOWN_CLASSES), self.cfg).fit(
            {k: tr["T"][k] for k in T_KEYS}, tr_astro, y_tr, astro_scaler=self.astro_scaler
        )
        self.views = list(views)
        for v in self.views:
            self.view_dets[v] = V6ViewDetector(v, self.cfg).fit(
                tr[v]["emb_final"], tr[v]["emb_ctr"], tr["T"]["emb_final"], y_tr
            )
        return self

    def raw_scores(self, feats: dict[str, dict[str, np.ndarray]], astro: np.ndarray) -> dict[str, np.ndarray]:
        raw = self.v4.score({k: feats["T"][k] for k in T_KEYS}, astro)
        for v in self.views:
            raw.update(self.view_dets[v].score(feats[v]["emb_final"], feats[v]["emb_ctr"], feats["T"]["emb_final"]))
        return raw

    def fit_calibrators(self, cal_raw: dict[str, np.ndarray], cal_feats: dict[str, dict[str, np.ndarray]], y_cal: np.ndarray) -> None:
        self.calibrators = {k: RankProbitCalibrator.fit(v) for k, v in cal_raw.items()}
        self.temps = {"T": float(fit_temperature(cal_feats["T"]["logits"], y_cal))}
        if "ftd" in cal_feats and "logits" in cal_feats["ftd"]:
            self.temps["ftd"] = float(fit_temperature(cal_feats["ftd"]["logits"], y_cal))
            self.ftd_logit_w = 0.50
        else:
            self.ftd_logit_w = 0.0

    def predict_closed(self, feats: dict[str, dict[str, np.ndarray]], ftd_w: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        w = self.ftd_logit_w if ftd_w is None else float(ftd_w)
        p_t = softmax_np(feats["T"]["logits"], self.temps["T"])
        if w > 0.0 and "ftd" in feats and "logits" in feats["ftd"] and "ftd" in self.temps:
            p_f = softmax_np(feats["ftd"]["logits"], self.temps["ftd"])
            p = (1.0 - w) * p_t + w * p_f
        else:
            p = p_t
        return p.argmax(-1).astype(np.int64), p

    def blocks(self, feats: dict[str, dict[str, np.ndarray]], astro: np.ndarray) -> dict[str, np.ndarray]:
        raw = self.raw_scores(feats, astro)
        cal = {k: self.calibrators[k].transform(v) for k, v in raw.items()}
        return make_v6_blocks(cal, self.views)


def fit_v6(
    tr: dict, cal: dict, tr_astro: np.ndarray, cal_astro: np.ndarray,
    y_tr: np.ndarray, y_cal: np.ndarray, views: list[str], cfg: OODConfig = OODConfig()
) -> tuple[V6Scorer, dict[str, np.ndarray]]:
    sc = V6Scorer(cfg).fit_detectors(tr, tr_astro, y_tr, views)
    sc.fit_calibrators(sc.raw_scores(cal, cal_astro), cal, y_cal)
    return sc, sc.blocks(cal, cal_astro)


def save_bank_v6(
    path: Path, scorer: V6Scorer, tr: dict, tr_astro: np.ndarray, y_tr: np.ndarray,
    cal_blocks: dict[str, np.ndarray], model_filename: str, run_name: str,
    active_fusion: str, cfg: OODConfig = OODConfig()
) -> dict[str, float]:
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
    taus = {f: smoothed_val_quantile(s, cfg.default_id_quantile) for f, s in cal_blocks.items() if f.startswith("S_")}
    for f, sc in cal_blocks.items():
        if f.startswith("S_"):
            t[f"cal_fusion__{f}"] = np.asarray(sc, np.float64)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_np(t, str(path), metadata={
        "mode": "v6", "run_name": run_name, "model_filename": model_filename,
        "views": json.dumps(scorer.views), "active_fusion": active_fusion,
        "taus": json.dumps(taus), "default_q": str(cfg.default_id_quantile),
        "temps": json.dumps(scorer.temps), "ftd_logit_w": str(scorer.ftd_logit_w),
    })
    return taus


def load_bank_v6(path: Path, cfg: OODConfig = OODConfig()) -> tuple[V6Scorer, dict[str, Any]]:
    with safe_open(str(path), framework="numpy") as f:
        meta = dict(f.metadata() or {})
    raw = load_np(str(path))
    views = json.loads(meta["views"])
    tr: dict[str, dict[str, np.ndarray]] = {"T": {k: raw[f"train__T__{k}"] for k in T_KEYS}}
    for v in views:
        tr[v] = {k: raw[f"train__{v}__{k}"] for k in ("emb_final", "emb_ctr")}
    scaler = AstroFeatureScaler.from_tensors(
        {k[len("astro_scaler__"):]: v for k, v in raw.items() if k.startswith("astro_scaler__")}
    )
    sc = V6Scorer(cfg).fit_detectors(tr, raw["train_astro"], raw["train_labels"].astype(np.int64), views, astro_scaler=scaler)
    names = {k[len("cal__"):-len("__gx")] for k in raw if k.startswith("cal__") and k.endswith("__gx")}
    sc.calibrators = {
        n: RankProbitCalibrator.from_tensors(raw[f"cal__{n}__gx"], raw[f"cal__{n}__gz"], raw[f"cal__{n}__meta"])
        for n in names
    }
    sc.temps = {k: float(v) for k, v in json.loads(meta["temps"]).items()}
    sc.ftd_logit_w = float(meta.get("ftd_logit_w", "0.0"))
    meta["taus"] = json.loads(meta["taus"])
    meta["views"] = views
    meta["cal_fusions"] = {k[len("cal_fusion__"):]: v for k, v in raw.items() if k.startswith("cal_fusion__")}
    return sc, meta
