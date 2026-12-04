"""Phase 1 (v4_master) + Phase 2 (v4_dual_5fold with Unnormalized Reverse Drift & N=10,000 OOF) OOD Engine.

STRICT INVARIANTS:
  - HIGHER score => MORE LIKELY `unknown` (OOD). LOWER => MORE LIKELY known (ID).
  - Strictly per-sample inductive (NEVER fits on test data).
  - Phase 1 (v4_master):
      S_v4 = 0.50 * B_react5 + 0.15 * B_spatial4 + 0.15 * B_xmod88 + 0.20 * B_studt
  - Phase 2 (v4_dual_5fold, exact N=10,000 OOF calibrated):
      S_dual_core   = 0.55 * B_react5 + 0.20 * B_frozen + 0.25 * B_rev_drift
      S_dual_master = 0.35 * B_react5 + 0.15 * B_frozen + 0.15 * B_rev_drift
                    + 0.10 * B_spatial4 + 0.10 * B_xmod88 + 0.10 * B_studt + 0.05 * RP(ens_jsd)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file as load_safetensors_np, save_file as save_safetensors_np
from scipy.optimize import minimize_scalar
from scipy.stats import norm
import torch
import torch.nn.functional as F

from astro_features import AstroFeatureScaler
from config import KNOWN_CLASSES, OODConfig

REACT5_SIGNALS: tuple[str, ...] = (
    "react_cl2n_sh010",
    "react_l2_sh010",
    "react_cl2n_pca256",
    "react_ctr_cl2n_pca256",
    "react_vim_cl2n_k256",
)
REACT5_2SIDE_SIGNALS: tuple[str, ...] = (
    "react2s_cl2n_sh010",
    "react2s_l2_sh010",
    "react2s_cl2n_pca256",
    "react2s_ctr_cl2n_pca256",
    "react2s_vim_cl2n_k256",
)
SPATIAL4_SIGNALS: tuple[str, ...] = (
    "sp_hd_r1_std",
    "sp_hd_a180_ch",
    "sp_b5_r1",
    "sp_b5_r2_std",
)
FROZEN5_SIGNALS: tuple[str, ...] = (
    "frz_cl2n_sh010",
    "frz_l2_sh010",
    "frz_cl2n_pca256",
    "frz_ctr_cl2n_pca256",
    "frz_vim_cl2n_k256",
)
V4_MASTER_SIGNALS: tuple[str, ...] = (
    REACT5_SIGNALS + REACT5_2SIDE_SIGNALS + SPATIAL4_SIGNALS + ("xmod88", "studt")
)
V4_DUAL_SIGNALS: tuple[str, ...] = (
    V4_MASTER_SIGNALS + FROZEN5_SIGNALS + ("rev_drift", "ens_jsd")
)


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / float(temperature)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    lt = torch.from_numpy(np.asarray(val_logits, dtype=np.float64))
    yt = torch.from_numpy(np.asarray(val_labels, dtype=np.int64))

    def _nll(log_t: float) -> float:
        return float(F.cross_entropy(lt / float(np.exp(log_t)), yt).item())

    res = minimize_scalar(_nll, bounds=(np.log(0.1), np.log(10.0)), method="bounded")
    return float(np.exp(res.x))


def cross_model_jsd(probs_list: Sequence[np.ndarray]) -> np.ndarray:
    """Strictly per-sample Jensen-Shannon divergence across temperature-calibrated fold probs."""
    if len(probs_list) < 2:
        n = len(probs_list[0]) if probs_list else 0
        return np.zeros(n, dtype=np.float64)
    stacked = np.stack([np.asarray(p, dtype=np.float64) for p in probs_list], axis=1)
    eps = 1e-12
    mean_p = stacked.mean(axis=1)
    h_mean = -(mean_p * np.log(np.clip(mean_p, eps, 1.0))).sum(axis=-1)
    h_models = -(stacked * np.log(np.clip(stacked, eps, 1.0))).sum(axis=-1).mean(axis=1)
    return np.maximum(h_mean - h_models, 0.0).astype(np.float64)


def _l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)


def smoothed_val_quantile(val_scores: np.ndarray, q: float) -> float:
    qs = np.clip([q - 0.005, q, q + 0.005], 0.001, 0.999)
    return float(np.mean(np.quantile(np.asarray(val_scores, dtype=np.float64), qs)))


def _fixed_shrink_precision(centered: np.ndarray, lam: float) -> np.ndarray:
    x = np.asarray(centered, dtype=np.float64)
    n, d = x.shape
    cov = (x.T @ x) / float(max(n, 1))
    mu = float(np.trace(cov)) / float(d)
    shrunk = (1.0 - float(lam)) * cov
    floor = max(mu * 1e-6, 1e-9)
    shrunk.flat[:: d + 1] += float(lam) * mu + floor
    eigvals, eigvecs = np.linalg.eigh(shrunk)
    eigvals = np.maximum(eigvals, floor)
    return (eigvecs * (1.0 / eigvals)) @ eigvecs.T


def _fit_pca_basis(x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    x64 = np.asarray(x, dtype=np.float64)
    mu0 = x64.mean(axis=0)
    xc = x64 - mu0[None, :]
    n, d = xc.shape
    cov = (xc.T @ xc) / float(max(n - 1, 1))
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    k_eff = min(int(k), d)
    return mu0, eigvecs[:, order[:k_eff]]


def _maha_min(x: np.ndarray, means: np.ndarray, prec: np.ndarray) -> np.ndarray:
    sq = np.empty((len(x), len(means)), dtype=np.float64)
    for c in range(len(means)):
        diff = x - means[c]
        sq[:, c] = np.sum((diff @ prec) * diff, axis=1)
    return np.sqrt(np.maximum(sq.min(axis=1), 0.0))


def _fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form Ridge regression Y ~ (X - x_mu) @ W + y_mu in float64."""
    x64 = np.asarray(x, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    x_mu = x64.mean(axis=0)
    y_mu = y64.mean(axis=0)
    xc = x64 - x_mu[None, :]
    yc = y64 - y_mu[None, :]
    d = xc.shape[1]
    gram = xc.T @ xc
    gram.flat[:: d + 1] += float(alpha)
    w = np.linalg.solve(gram, xc.T @ yc)
    return x_mu, y_mu, w


@dataclass
class RankProbitCalibrator:
    grid_x: np.ndarray
    grid_z: np.ndarray
    q_lo: float
    q_hi: float
    z_lo: float
    z_hi: float
    slope_lo: float
    slope_hi: float

    @classmethod
    def fit(cls, id_scores: np.ndarray, p_lo: float = 0.01, p_hi: float = 0.99) -> "RankProbitCalibrator":
        s = np.asarray(id_scores, dtype=np.float64)
        probs = np.linspace(p_lo, p_hi, 201)
        qx = np.quantile(s, probs)
        qz = norm.ppf(probs)
        q01, q05, q95, q99 = (
            float(np.quantile(s, p_lo)),
            float(np.quantile(s, 0.05)),
            float(np.quantile(s, 0.95)),
            float(np.quantile(s, p_hi)),
        )
        iqr_s = max(float(np.quantile(s, 0.75) - np.quantile(s, 0.25)) / 1.3489795, float(np.std(s)) * 0.25, 1e-6)
        z_lo, z05, z95, z_hi = float(norm.ppf(p_lo)), float(norm.ppf(0.05)), float(norm.ppf(0.95)), float(norm.ppf(p_hi))
        slope_hi = (z_hi - z95) / max(q99 - q95, iqr_s * 0.25, 1e-6)
        slope_lo = (z05 - z_lo) / max(q05 - q01, iqr_s * 0.25, 1e-6)
        return cls(qx.astype(np.float32), qz.astype(np.float32), q01, q99, z_lo, z_hi, slope_lo, slope_hi)

    def transform(self, scores: np.ndarray) -> np.ndarray:
        s = np.asarray(scores, dtype=np.float64)
        out = np.interp(s, self.grid_x.astype(np.float64), self.grid_z.astype(np.float64))
        hi = s > self.q_hi
        if np.any(hi):
            out[hi] = self.z_hi + self.slope_hi * (s[hi] - self.q_hi)
        lo = s < self.q_lo
        if np.any(lo):
            out[lo] = self.z_lo + self.slope_lo * (s[lo] - self.q_lo)
        return out

    def to_meta_vec(self) -> np.ndarray:
        return np.array([self.q_lo, self.q_hi, self.z_lo, self.z_hi, self.slope_lo, self.slope_hi], dtype=np.float32)

    @classmethod
    def from_tensors(cls, grid_x: np.ndarray, grid_z: np.ndarray, meta_vec: np.ndarray) -> "RankProbitCalibrator":
        m = np.asarray(meta_vec, dtype=np.float64)
        return cls(
            np.asarray(grid_x, dtype=np.float32),
            np.asarray(grid_z, dtype=np.float32),
            float(m[0]), float(m[1]), float(m[2]), float(m[3]), float(m[4]), float(m[5]),
        )


class _Norm5Det:
    """Reusable 5-signal CL2N/L2/PCA-256/ViM detector on (emb_final, emb_ctr)."""

    def __init__(self, num_classes: int = 5, cfg: OODConfig = OODConfig(), prefix: str = "") -> None:
        self.num_classes = int(num_classes)
        self.cfg = cfg
        self.prefix = prefix

    def fit(self, xf: np.ndarray, xc: np.ndarray, y: np.ndarray) -> "_Norm5Det":
        xf64 = np.asarray(xf, dtype=np.float64)
        xc64 = np.asarray(xc, dtype=np.float64)
        y64 = np.asarray(y, dtype=np.int64)
        k_cls = self.num_classes

        self.mu_f = xf64.mean(axis=0)
        self.mu_c = xc64.mean(axis=0)
        xf_cl2n = _l2_normalize(xf64 - self.mu_f[None, :])
        xf_l2 = _l2_normalize(xf64)
        xc_cl2n = _l2_normalize(xc64 - self.mu_c[None, :])

        self.cl2n_means = np.stack([xf_cl2n[y64 == c].mean(0) for c in range(k_cls)], 0)
        self.cl2n_prec = _fixed_shrink_precision(xf_cl2n - self.cl2n_means[y64], self.cfg.shrink_lam_full)
        self.l2_means = np.stack([xf_l2[y64 == c].mean(0) for c in range(k_cls)], 0)
        self.l2_prec = _fixed_shrink_precision(xf_l2 - self.l2_means[y64], self.cfg.shrink_lam_full)

        kf = min(self.cfg.pca_k, xf_cl2n.shape[1] // 2)
        self.pca_mu0, self.pca_basis = _fit_pca_basis(xf_cl2n, kf)
        zf = (xf_cl2n - self.pca_mu0[None, :]) @ self.pca_basis
        self.pca_means = np.stack([zf[y64 == c].mean(0) for c in range(k_cls)], 0)
        self.pca_prec = _fixed_shrink_precision(zf - self.pca_means[y64], self.cfg.shrink_lam_pca)

        kc = min(self.cfg.pca_k, xc_cl2n.shape[1] // 2)
        self.ctr_mu0, self.ctr_basis = _fit_pca_basis(xc_cl2n, kc)
        zc = (xc_cl2n - self.ctr_mu0[None, :]) @ self.ctr_basis
        self.ctr_means = np.stack([zc[y64 == c].mean(0) for c in range(k_cls)], 0)
        self.ctr_prec = _fixed_shrink_precision(zc - self.ctr_means[y64], self.cfg.shrink_lam_pca)
        return self

    def score(self, xf: np.ndarray, xc: np.ndarray) -> dict[str, np.ndarray]:
        xf64 = np.asarray(xf, dtype=np.float64)
        xc64 = np.asarray(xc, dtype=np.float64)
        xf_cl2n = _l2_normalize(xf64 - self.mu_f[None, :])
        xf_l2 = _l2_normalize(xf64)
        xc_cl2n = _l2_normalize(xc64 - self.mu_c[None, :])

        s1 = _maha_min(xf_cl2n, self.cl2n_means, self.cl2n_prec)
        s2 = _maha_min(xf_l2, self.l2_means, self.l2_prec)
        df = xf_cl2n - self.pca_mu0[None, :]
        zf = df @ self.pca_basis
        s3 = _maha_min(zf, self.pca_means, self.pca_prec)
        s5 = np.linalg.norm(df - (zf @ self.pca_basis.T), axis=-1)
        zc = (xc_cl2n - self.ctr_mu0[None, :]) @ self.ctr_basis
        s4 = _maha_min(zc, self.ctr_means, self.ctr_prec)
        p = self.prefix
        return {
            f"{p}cl2n_sh010": s1,
            f"{p}l2_sh010": s2,
            f"{p}cl2n_pca256": s3,
            f"{p}ctr_cl2n_pca256": s4,
            f"{p}vim_cl2n_k256": s5,
        }


class _SingleCL2NMaha:
    def __init__(self, num_classes: int = 5, lam: float = 0.10) -> None:
        self.num_classes = int(num_classes)
        self.lam = float(lam)

    def fit(self, x: np.ndarray, y: np.ndarray) -> "_SingleCL2NMaha":
        x64 = np.asarray(x, dtype=np.float64)
        y64 = np.asarray(y, dtype=np.int64)
        self.mu0 = x64.mean(axis=0)
        xc = _l2_normalize(x64 - self.mu0[None, :])
        self.means = np.stack([xc[y64 == c].mean(0) for c in range(self.num_classes)], 0)
        self.prec = _fixed_shrink_precision(xc - self.means[y64], self.lam)
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        xc = _l2_normalize(np.asarray(x, dtype=np.float64) - self.mu0[None, :])
        return _maha_min(xc, self.means, self.prec)


class V4MasterDetector:
    """Computes ALL Phase 1 signals strictly from train: B_react5 (+2side diag), B_spatial4, B_xmod88, B_studt."""

    def __init__(self, num_classes: int = 5, cfg: OODConfig = OODConfig()) -> None:
        self.num_classes = int(num_classes)
        self.cfg = cfg

    def fit(
        self,
        tr_feats: dict[str, np.ndarray],
        tr_astro: np.ndarray,
        y_tr: np.ndarray,
        astro_scaler: AstroFeatureScaler | None = None,
    ) -> "V4MasterDetector":
        y = np.asarray(y_tr, dtype=np.int64)
        ef = np.asarray(tr_feats["emb_final"], dtype=np.float64)
        ec = np.asarray(tr_feats["emb_ctr"], dtype=np.float64)

        # 1a. ReAct upper clip (q98) strictly on train
        self.c_hi_f = np.quantile(ef, self.cfg.react_q_hi, axis=0)
        self.c_hi_c = np.quantile(ec, self.cfg.react_q_hi, axis=0)
        ef_r = np.minimum(ef, self.c_hi_f[None, :])
        ec_r = np.minimum(ec, self.c_hi_c[None, :])
        self.react5_det = _Norm5Det(self.num_classes, self.cfg, prefix="react_").fit(ef_r, ec_r, y)

        # 1b. Two-sided ReAct diagnostic [q03, q97]
        self.c2_lo_f = np.quantile(ef, self.cfg.react_q_2side_lo, axis=0)
        self.c2_hi_f = np.quantile(ef, self.cfg.react_q_2side_hi, axis=0)
        self.c2_lo_c = np.quantile(ec, self.cfg.react_q_2side_lo, axis=0)
        self.c2_hi_c = np.quantile(ec, self.cfg.react_q_2side_hi, axis=0)
        ef_2s = np.clip(ef, self.c2_lo_f[None, :], self.c2_hi_f[None, :])
        ec_2s = np.clip(ec, self.c2_lo_c[None, :], self.c2_hi_c[None, :])
        self.react2s_det = _Norm5Det(self.num_classes, self.cfg, prefix="react2s_").fit(ef_2s, ec_2s, y)

        # 2. B_spatial4: cl2n_sh010 on hd_r1_std, hd_a180_ch, b5_r1, b5_r2_std
        self.sp_dets = {
            "sp_hd_r1_std": _SingleCL2NMaha(self.num_classes, self.cfg.shrink_lam_full).fit(tr_feats["hd_r1_std"], y),
            "sp_hd_a180_ch": _SingleCL2NMaha(self.num_classes, self.cfg.shrink_lam_full).fit(tr_feats["hd_a180_ch"], y),
            "sp_b5_r1": _SingleCL2NMaha(self.num_classes, self.cfg.shrink_lam_full).fit(tr_feats["b5_r1"], y),
            "sp_b5_r2_std": _SingleCL2NMaha(self.num_classes, self.cfg.shrink_lam_full).fit(tr_feats["b5_r2_std"], y),
        }

        # 3. B_xmod88: Ridge CL2N(emb_final) -> scaled_astro_88d; UNNORMALIZED shrinkage Maha (lam=0.05) on residual!
        self.astro_scaler = astro_scaler if astro_scaler is not None else AstroFeatureScaler.fit(tr_astro)
        xa = self.astro_scaler.transform(tr_astro).astype(np.float64)
        self.xmod_mu_f = ef.mean(axis=0)
        ef_cl2n = _l2_normalize(ef - self.xmod_mu_f[None, :])
        self.xmod_xmu, self.xmod_ymu, self.xmod_w = _fit_ridge(ef_cl2n, xa, alpha=self.cfg.xmod_ridge_alpha)
        res_tr = xa - ((ef_cl2n - self.xmod_xmu[None, :]) @ self.xmod_w + self.xmod_ymu[None, :])
        self.xmod_res_mu = res_tr.mean(axis=0)
        self.xmod_res_prec = _fixed_shrink_precision(res_tr - self.xmod_res_mu[None, :], self.cfg.xmod_maha_lam)

        # 4. B_studt: Heteroscedastic Student-t PCA-128 NLL on ReAct-CL2N(emb_final)
        self.st_mu_f = ef_r.mean(axis=0)
        ef_rcl2n = _l2_normalize(ef_r - self.st_mu_f[None, :])
        self.st_pca_mu0, self.st_pca_basis = _fit_pca_basis(ef_rcl2n, self.cfg.studt_pca_k)
        z_tr = (ef_rcl2n - self.st_pca_mu0[None, :]) @ self.st_pca_basis
        d_st = z_tr.shape[1]
        self.st_means = np.stack([z_tr[y == c].mean(0) for c in range(self.num_classes)], 0)
        centered_pool = z_tr - self.st_means[y]
        cov_pool = (centered_pool.T @ centered_pool) / float(max(len(z_tr), 1))
        lam_bar = float(np.trace(cov_pool)) / float(d_st)

        self.st_precs: list[np.ndarray] = []
        self.st_logdets: list[float] = []
        w_p = float(self.cfg.studt_shrink_pool)
        for c in range(self.num_classes):
            zc = z_tr[y == c] - self.st_means[c][None, :]
            cov_c = (zc.T @ zc) / float(max(len(zc), 1))
            cov_reg = (1.0 - w_p) * cov_c + w_p * cov_pool
            cov_reg.flat[:: d_st + 1] += 1e-4 * max(lam_bar, 1e-9)
            eigvals, eigvecs = np.linalg.eigh(cov_reg)
            eigvals = np.maximum(eigvals, 1e-12)
            prec_c = (eigvecs * (1.0 / eigvals)) @ eigvecs.T
            logdet_c = float(np.sum(np.log(eigvals)))
            self.st_precs.append(prec_c)
            self.st_logdets.append(logdet_c)
        return self

    def score(self, feats: dict[str, np.ndarray], astro: np.ndarray) -> dict[str, np.ndarray]:
        ef = np.asarray(feats["emb_final"], dtype=np.float64)
        ec = np.asarray(feats["emb_ctr"], dtype=np.float64)
        out: dict[str, np.ndarray] = {}

        # 1a & 1b
        ef_r = np.minimum(ef, self.c_hi_f[None, :])
        ec_r = np.minimum(ec, self.c_hi_c[None, :])
        out.update(self.react5_det.score(ef_r, ec_r))

        ef_2s = np.clip(ef, self.c2_lo_f[None, :], self.c2_hi_f[None, :])
        ec_2s = np.clip(ec, self.c2_lo_c[None, :], self.c2_hi_c[None, :])
        out.update(self.react2s_det.score(ef_2s, ec_2s))

        # 2. Spatial4
        out["sp_hd_r1_std"] = self.sp_dets["sp_hd_r1_std"].score(feats["hd_r1_std"])
        out["sp_hd_a180_ch"] = self.sp_dets["sp_hd_a180_ch"].score(feats["hd_a180_ch"])
        out["sp_b5_r1"] = self.sp_dets["sp_b5_r1"].score(feats["b5_r1"])
        out["sp_b5_r2_std"] = self.sp_dets["sp_b5_r2_std"].score(feats["b5_r2_std"])

        # 3. Cross-modal 88-D residual (UNNORMALIZED Mahalanobis!)
        xa = self.astro_scaler.transform(astro).astype(np.float64)
        ef_cl2n = _l2_normalize(ef - self.xmod_mu_f[None, :])
        res = xa - ((ef_cl2n - self.xmod_xmu[None, :]) @ self.xmod_w + self.xmod_ymu[None, :])
        dr = res - self.xmod_res_mu[None, :]
        out["xmod88"] = np.sqrt(np.maximum(np.sum((dr @ self.xmod_res_prec) * dr, axis=1), 0.0))

        # 4. Heteroscedastic Student-t PCA-128 NLL
        ef_rcl2n = _l2_normalize(ef_r - self.st_mu_f[None, :])
        z = (ef_rcl2n - self.st_pca_mu0[None, :]) @ self.st_pca_basis
        d_st = z.shape[1]
        nu = float(self.cfg.studt_df)
        nlls = np.empty((len(z), self.num_classes), dtype=np.float64)
        for c in range(self.num_classes):
            dz = z - self.st_means[c][None, :]
            d2 = np.maximum(np.sum((dz @ self.st_precs[c]) * dz, axis=1), 0.0)
            nlls[:, c] = 0.5 * self.st_logdets[c] + 0.5 * (nu + float(d_st)) * np.log1p(d2 / nu)
        out["studt"] = nlls.min(axis=1)
        return out


class DualFrozenDriftDetector:
    """Phase 2 detector for B_frozen (Frozen Base Norm5) + UNNORMALIZED Reverse Feature Drift (B_rev_drift)."""

    def __init__(self, num_classes: int = 5, cfg: OODConfig = OODConfig()) -> None:
        self.num_classes = int(num_classes)
        self.cfg = cfg

    def fit(
        self,
        tr_base_f: np.ndarray,
        tr_base_c: np.ndarray,
        tr_ft_f: np.ndarray,
        y_tr: np.ndarray,
    ) -> "DualFrozenDriftDetector":
        bf = np.asarray(tr_base_f, dtype=np.float64)
        bc = np.asarray(tr_base_c, dtype=np.float64)
        ff = np.asarray(tr_ft_f, dtype=np.float64)
        y = np.asarray(y_tr, dtype=np.int64)

        self.frozen_det = _Norm5Det(self.num_classes, self.cfg, prefix="frz_").fit(bf, bc, y)

        # Unnormalized Reverse Feature-Drift: Ridge CL2N(phi_ft) -> CL2N(phi_base)
        self.mu_ft = ff.mean(axis=0)
        self.mu_base = bf.mean(axis=0)
        u_ft = _l2_normalize(ff - self.mu_ft[None, :])
        u_base = _l2_normalize(bf - self.mu_base[None, :])
        self.rev_xmu, self.rev_ymu, self.rev_w = _fit_ridge(u_ft, u_base, alpha=self.cfg.rev_drift_ridge_alpha)
        r_tr = u_base - ((u_ft - self.rev_xmu[None, :]) @ self.rev_w + self.rev_ymu[None, :])
        # CRITICAL: DO NOT L2-normalize r_tr! Score UNNORMALIZED shrinkage Maha (lam=0.10)!
        self.rev_res_mu = r_tr.mean(axis=0)
        self.rev_res_prec = _fixed_shrink_precision(r_tr - self.rev_res_mu[None, :], self.cfg.rev_drift_maha_lam)
        return self

    def score(self, base_f: np.ndarray, base_c: np.ndarray, ft_f: np.ndarray) -> dict[str, np.ndarray]:
        bf = np.asarray(base_f, dtype=np.float64)
        bc = np.asarray(base_c, dtype=np.float64)
        ff = np.asarray(ft_f, dtype=np.float64)
        out = self.frozen_det.score(bf, bc)

        u_ft = _l2_normalize(ff - self.mu_ft[None, :])
        u_base = _l2_normalize(bf - self.mu_base[None, :])
        r_rev = u_base - ((u_ft - self.rev_xmu[None, :]) @ self.rev_w + self.rev_ymu[None, :])
        dr = r_rev - self.rev_res_mu[None, :]
        out["rev_drift"] = np.sqrt(np.maximum(np.sum((dr @ self.rev_res_prec) * dr, axis=1), 0.0))
        return out


def combine_blocks(cal_s: dict[str, np.ndarray], is_dual: bool) -> dict[str, np.ndarray]:
    b_react5 = np.mean([cal_s[k] for k in REACT5_SIGNALS], axis=0)
    b_react5_2s = np.mean([cal_s[k] for k in REACT5_2SIDE_SIGNALS], axis=0)
    b_spatial4 = np.mean([cal_s[k] for k in SPATIAL4_SIGNALS], axis=0)
    b_xmod88 = cal_s["xmod88"]
    b_studt = cal_s["studt"]
    s_v4 = 0.50 * b_react5 + 0.15 * b_spatial4 + 0.15 * b_xmod88 + 0.20 * b_studt

    out = {
        "B_react5": b_react5,
        "B_react5_2side": b_react5_2s,
        "B_spatial4": b_spatial4,
        "B_xmod88": b_xmod88,
        "B_studt": b_studt,
        "S_v4": s_v4,
    }
    if is_dual:
        b_frozen = np.mean([cal_s[k] for k in FROZEN5_SIGNALS], axis=0)
        b_rev = cal_s["rev_drift"]
        b_jsd = cal_s["ens_jsd"]
        s_dual_core = 0.55 * b_react5 + 0.20 * b_frozen + 0.25 * b_rev
        s_dual_master = (
            0.35 * b_react5
            + 0.15 * b_frozen
            + 0.15 * b_rev
            + 0.10 * b_spatial4
            + 0.10 * b_xmod88
            + 0.10 * b_studt
            + 0.05 * b_jsd
        )
        out.update({
            "B_frozen": b_frozen,
            "B_rev_drift": b_rev,
            "ens_jsd": b_jsd,
            "S_dual_core": s_dual_core,
            "S_dual_master": s_dual_master,
        })
    return out


# ---------------------------------------------------------------------------
# Exact Per-Class U x K Simulator at pi = 0.302 (plus pooled diagnostic)
# ---------------------------------------------------------------------------

def simulate_per_class_uk(
    val_y: np.ndarray,
    val_preds: np.ndarray,
    val_scores: np.ndarray,
    test_preds: np.ndarray,
    test_scores: np.ndarray,
    id_quantile: float,
    ood_prior: float = 0.302,
    use_smoothed_tau: bool = True,
) -> dict[str, Any]:
    """Exact per-class U x K simulator accounting for per-class val FPR, confusion matrix, and test unknown absorption."""
    tau = smoothed_val_quantile(val_scores, id_quantile) if use_smoothed_tau else float(np.quantile(val_scores, id_quantile))
    n_cls = len(KNOWN_CLASSES)
    pi = float(ood_prior)
    p_known = 1.0 - pi
    p_c = p_known / float(n_cls)

    fpr = float(np.mean(val_scores > tau))
    r_test = float(np.mean(test_scores > tau))
    tp_u = max(r_test - p_known * fpr, 0.0)
    fp_u = p_known * fpr
    fn_u = max(pi - tp_u, 0.0)
    u_f1 = 2.0 * tp_u / max(2.0 * tp_u + fp_u + fn_u, 1e-12)

    val_acc_m = val_scores <= tau
    test_acc_m = test_scores <= tau
    tp_cs = np.zeros(n_cls, dtype=np.float64)
    fn_cs = np.zeros(n_cls, dtype=np.float64)
    fp_known_cs = np.zeros(n_cls, dtype=np.float64)
    id_acc_pred_cs = np.zeros(n_cls, dtype=np.float64)
    test_acc_pred_cs = np.zeros(n_cls, dtype=np.float64)
    val_fpr_cs = np.zeros(n_cls, dtype=np.float64)

    for c in range(n_cls):
        m_true = val_y == c
        val_fpr_cs[c] = float(np.mean(val_scores[m_true] > tau))
        tp_cs[c] = p_c * float(np.mean((val_preds[m_true] == c) & val_acc_m[m_true]))
        fn_cs[c] = p_c - tp_cs[c]
        test_acc_pred_cs[c] = float(np.mean((test_preds == c) & test_acc_m))
        for j in range(n_cls):
            if j == c:
                continue
            m_j = val_y == j
            fp_known_cs[c] += p_c * float(np.mean((val_preds[m_j] == c) & val_acc_m[m_j]))
        id_acc_pred_cs[c] = tp_cs[c] + fp_known_cs[c]

    excess = np.maximum(test_acc_pred_cs - id_acc_pred_cs, 0.0)
    if excess.sum() > 1e-12:
        fp_unk_cs = fn_u * (excess / excess.sum())
    else:
        fp_unk_cs = np.full(n_cls, fn_u / float(n_cls), dtype=np.float64)

    f1_cs = np.array(
        [2.0 * tp_cs[c] / max(2.0 * tp_cs[c] + fp_known_cs[c] + fp_unk_cs[c] + fn_cs[c], 1e-12) for c in range(n_cls)],
        dtype=np.float64,
    )
    k_f1 = float(f1_cs.mean())
    return {
        "tau": tau,
        "fpr": fpr,
        "test_unk_rate": r_test,
        "U": u_f1,
        "K": k_f1,
        "score": u_f1 * k_f1,
        "per_class_f1": f1_cs.tolist(),
        "val_fpr_pct": (val_fpr_cs * 100.0).tolist(),
    }


# ---------------------------------------------------------------------------
# Save & Load Exempt Banks (Phase 1 v4_master + Phase 2 v4_dual_5fold)
# ---------------------------------------------------------------------------

def fit_and_save_v4_master_bank(
    bank_path: Path,
    run_name: str,
    model_filename: str,
    tr_ext: dict[str, np.ndarray],
    va_ext: dict[str, np.ndarray],
    y_tr: np.ndarray,
    y_va: np.ndarray,
    tr_astro: np.ndarray,
    va_astro: np.ndarray,
    cfg: OODConfig = OODConfig(),
) -> dict[str, Any]:
    temp = fit_temperature(va_ext["logits"], y_va)
    astro_scaler = AstroFeatureScaler.fit(tr_astro)
    det = V4MasterDetector(len(KNOWN_CLASSES), cfg).fit(tr_ext, tr_astro, y_tr, astro_scaler=astro_scaler)
    va_raw = det.score(va_ext, va_astro)

    calibrators = {k: RankProbitCalibrator.fit(v) for k, v in va_raw.items()}
    va_cal = {k: calibrators[k].transform(v) for k, v in va_raw.items()}
    va_blocks = combine_blocks(va_cal, is_dual=False)
    tau = smoothed_val_quantile(va_blocks["S_v4"], cfg.default_id_quantile)

    tensors: dict[str, np.ndarray] = {
        "train_emb_final": tr_ext["emb_final"].astype(np.float32),
        "train_emb_ctr": tr_ext["emb_ctr"].astype(np.float32),
        "train_hd_r1_std": tr_ext["hd_r1_std"].astype(np.float32),
        "train_hd_a180_ch": tr_ext["hd_a180_ch"].astype(np.float32),
        "train_b5_r1": tr_ext["b5_r1"].astype(np.float32),
        "train_b5_r2_std": tr_ext["b5_r2_std"].astype(np.float32),
        "train_labels": np.asarray(y_tr, dtype=np.int64),
        "train_astro": np.asarray(tr_astro, dtype=np.float32),
        "temperatures": np.array([temp], dtype=np.float32),
        "tau": np.array([tau], dtype=np.float32),
    }
    for k, v in astro_scaler.to_tensors().items():
        tensors[f"astro_scaler__{k}"] = v
    for k, cal in calibrators.items():
        tensors[f"cal__{k}__gx"] = cal.grid_x
        tensors[f"cal__{k}__gz"] = cal.grid_z
        tensors[f"cal__{k}__meta"] = cal.to_meta_vec()

    bank_path.parent.mkdir(parents=True, exist_ok=True)
    save_safetensors_np(
        tensors,
        str(bank_path),
        metadata={"mode": "v4_master", "run_name": run_name, "model_filename": model_filename, "active_fusion": "S_v4"},
    )
    return {"temperature": temp, "tau": tau, "va_blocks": va_blocks, "va_cal": va_cal}


def fit_and_save_v4_dual_5fold_bank(
    bank_path: Path,
    run_name: str,
    model_filename: str,
    oof_feats: dict[str, np.ndarray],
    base_feats: dict[str, np.ndarray],
    oof_raw: dict[str, np.ndarray],
    all_labels: np.ndarray,
    all_astro: np.ndarray,
    fold_temps: list[float],
    cfg: OODConfig = OODConfig(),
) -> dict[str, Any]:
    """Fit Rank-Probit calibrators on ALL N=10,000 exact OOF raw scores & full 10,000-sample inductive bank."""
    calibrators = {k: RankProbitCalibrator.fit(v) for k, v in oof_raw.items()}
    oof_cal = {k: calibrators[k].transform(v) for k, v in oof_raw.items()}
    oof_blocks = combine_blocks(oof_cal, is_dual=True)

    tau_core = smoothed_val_quantile(oof_blocks["S_dual_core"], cfg.default_id_quantile)
    tau_master = smoothed_val_quantile(oof_blocks["S_dual_master"], cfg.default_id_quantile)
    astro_scaler = AstroFeatureScaler.fit(all_astro)

    tensors: dict[str, np.ndarray] = {
        "train_emb_final": oof_feats["emb_final"].astype(np.float32),
        "train_emb_ctr": oof_feats["emb_ctr"].astype(np.float32),
        "train_hd_r1_std": oof_feats["hd_r1_std"].astype(np.float32),
        "train_hd_a180_ch": oof_feats["hd_a180_ch"].astype(np.float32),
        "train_b5_r1": oof_feats["b5_r1"].astype(np.float32),
        "train_b5_r2_std": oof_feats["b5_r2_std"].astype(np.float32),
        "train_base_final": base_feats["emb_final"].astype(np.float32),
        "train_base_ctr": base_feats["emb_ctr"].astype(np.float32),
        "train_labels": np.asarray(all_labels, dtype=np.int64),
        "train_astro": np.asarray(all_astro, dtype=np.float32),
        "temperatures": np.asarray(fold_temps, dtype=np.float32),
        "tau": np.array([tau_master], dtype=np.float32),
        "tau_core": np.array([tau_core], dtype=np.float32),
        "tau_master": np.array([tau_master], dtype=np.float32),
    }
    for k, v in astro_scaler.to_tensors().items():
        tensors[f"astro_scaler__{k}"] = v
    for k, cal in calibrators.items():
        tensors[f"cal__{k}__gx"] = cal.grid_x
        tensors[f"cal__{k}__gz"] = cal.grid_z
        tensors[f"cal__{k}__meta"] = cal.to_meta_vec()

    bank_path.parent.mkdir(parents=True, exist_ok=True)
    save_safetensors_np(
        tensors,
        str(bank_path),
        metadata={
            "mode": "v4_dual_5fold",
            "run_name": run_name,
            "model_filename": model_filename,
            "active_fusion": "S_dual_master",
        },
    )
    return {
        "temperatures": fold_temps,
        "tau_core": tau_core,
        "tau_master": tau_master,
        "oof_blocks": oof_blocks,
        "oof_cal": oof_cal,
    }


class V4InferenceEngine:
    """Strictly per-sample inductive inference engine for Phase 1 (v4_master) OR Phase 2 (v4_dual_5fold)."""

    def __init__(self, bank_path: Path, cfg: OODConfig = OODConfig()) -> None:
        self.bank_path = Path(bank_path)
        self.cfg = cfg
        with safe_open(str(self.bank_path), framework="numpy") as f:
            meta = f.metadata() or {}
        raw = load_safetensors_np(str(self.bank_path))

        self.mode = meta["mode"]  # "v4_master" or "v4_dual_5fold"
        self.is_dual = self.mode == "v4_dual_5fold"
        self.run_name = meta.get("run_name", self.mode)
        self.model_filename = meta["model_filename"]
        self.active_fusion = meta.get("active_fusion", "S_dual_master" if self.is_dual else "S_v4")
        self.temperatures = [float(t) for t in raw["temperatures"].tolist()]
        self.tau = float(raw["tau"][0])
        self.taus = {
            "S_v4": float(raw["tau"][0]),
            "S_dual_core": float(raw["tau_core"][0]) if "tau_core" in raw else float(raw["tau"][0]),
            "S_dual_master": float(raw["tau_master"][0]) if "tau_master" in raw else float(raw["tau"][0]),
        }

        tr_feats = {
            "emb_final": raw["train_emb_final"],
            "emb_ctr": raw["train_emb_ctr"],
            "hd_r1_std": raw["train_hd_r1_std"],
            "hd_a180_ch": raw["train_hd_a180_ch"],
            "b5_r1": raw["train_b5_r1"],
            "b5_r2_std": raw["train_b5_r2_std"],
        }
        y_tr = raw["train_labels"].astype(np.int64)
        scaler_dict = {k[len("astro_scaler__"):]: v for k, v in raw.items() if k.startswith("astro_scaler__")}
        astro_scaler = AstroFeatureScaler.from_tensors(scaler_dict)
        self.v4_det = V4MasterDetector(len(KNOWN_CLASSES), self.cfg).fit(
            tr_feats, raw["train_astro"], y_tr, astro_scaler=astro_scaler
        )

        self.dual_det: DualFrozenDriftDetector | None = None
        if self.is_dual:
            self.dual_det = DualFrozenDriftDetector(len(KNOWN_CLASSES), self.cfg).fit(
                raw["train_base_final"], raw["train_base_ctr"], raw["train_emb_final"], y_tr
            )

        sig_list = V4_DUAL_SIGNALS if self.is_dual else V4_MASTER_SIGNALS
        self.calibrators = {
            k: RankProbitCalibrator.from_tensors(raw[f"cal__{k}__gx"], raw[f"cal__{k}__gz"], raw[f"cal__{k}__meta"])
            for k in sig_list
        }

    def score_batch(
        self,
        feats: dict[str, np.ndarray],
        astro: np.ndarray,
        base_feats: dict[str, np.ndarray] | None = None,
        fold_logits: list[np.ndarray] | None = None,
        fusion_name: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
        raw_s = self.v4_det.score(feats, astro)
        if self.is_dual:
            assert self.dual_det is not None and base_feats is not None and fold_logits is not None
            raw_s.update(self.dual_det.score(base_feats["emb_final"], base_feats["emb_ctr"], feats["emb_final"]))
            probs_list = [softmax_np(lg, t) for lg, t in zip(fold_logits, self.temperatures)]
            ens_probs = np.mean(probs_list, axis=0)
            pred_cls = ens_probs.argmax(axis=-1).astype(np.int64)
            raw_s["ens_jsd"] = cross_model_jsd(probs_list)
        else:
            pred_cls = feats["logits"].argmax(axis=-1).astype(np.int64)

        cal_s = {k: self.calibrators[k].transform(v) for k, v in raw_s.items()}
        blocks = combine_blocks(cal_s, is_dual=self.is_dual)
        fn = fusion_name if fusion_name is not None else self.active_fusion
        return pred_cls, blocks[fn], cal_s, blocks


def run_ood_sign_assertions() -> None:
    rng = np.random.default_rng(7)
    n_tr, d, da = 400, 64, 16
    y = rng.integers(0, 5, size=n_tr)
    centers = rng.normal(0.0, 4.0, size=(5, d))
    tr_f = centers[y] + rng.normal(0.0, 0.3, size=(n_tr, d))
    id_f = centers[rng.integers(0, 5, size=100)] + rng.normal(0.0, 0.3, size=(100, d))
    ood_f = rng.normal(0.0, 5.0, size=(100, d))

    w_true = rng.normal(0.0, 0.5, size=(d, da))
    tr_a = (tr_f @ w_true + rng.normal(0.0, 0.2, size=(n_tr, da))).astype(np.float32)
    id_a = (id_f @ w_true + rng.normal(0.0, 0.2, size=(100, da))).astype(np.float32)
    ood_a = rng.normal(0.0, 5.0, size=(100, da)).astype(np.float32)

    mk = lambda x: {"emb_final": x, "emb_ctr": x, "hd_r1_std": x, "hd_a180_ch": x, "b5_r1": x[:, :32], "b5_r2_std": x[:, :32]}
    cfg = OODConfig(pca_k=32, studt_pca_k=24)
    det = V4MasterDetector(5, cfg).fit(mk(tr_f), tr_a, y)
    si, so = det.score(mk(id_f), id_a), det.score(mk(ood_f), ood_a)
    for k in V4_MASTER_SIGNALS:
        assert float(np.median(so[k])) > float(np.median(si[k])), f"Sign failure on {k}"

    dd = DualFrozenDriftDetector(5, cfg).fit(tr_f, tr_f, tr_f + rng.normal(0, 0.05, tr_f.shape), y)
    sdi = dd.score(id_f, id_f, id_f + rng.normal(0, 0.05, id_f.shape))
    sdo = dd.score(ood_f, ood_f, id_f)  # collapsed ft onto ID while base stays OOD!
    assert float(np.median(sdo["rev_drift"])) > float(np.median(sdi["rev_drift"])), "Sign failure on rev_drift"
