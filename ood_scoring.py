"""Exempt bank builder, 3-Block Semantic OOD Engine, diagnostic GMM, and Robust Multi-Prior LOCO optimizer.

STRICT INVARIANTS:
  - HIGHER score => MORE LIKELY `unknown` (OOD). LOWER => MORE LIKELY known (ID).
  - Strictly inductive per-sample scoring (NEVER fits on test data).
  - Pruned noisy signals: ZERO RMDS, PerClassCalibrator, LogitNorm+Energy, raw Z-scoring,
    astro_knn, knn_mid, cosine_proto, or knn_multi_final in the default fusion pool.
  - 3-Block Semantic Pooling (only 2-3 DOF):
      B_final    = mean(RP(maha_final), RP(maha_l2_final), RP(maha_pcc_final), RP(vim_resid_final))
      B_mid      = RP(maha_mid)
      B_astro    = 0.5 * RP(astro_maha) + 0.5 * RP(astro_maha_pcc_pred)
      B_disagree = RP(ens_jsd_cal)  [multi-model ensembles only]
  - Optional diagnostic signal `gmm_pcc_l2` (2-component per-class GMM on L2(emb_final), 0 model params).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from safetensors.numpy import load_file as load_safetensors_np, save_file as save_safetensors_np
from scipy.optimize import minimize_scalar
from scipy.stats import norm
from sklearn.cluster import KMeans
from sklearn.metrics import f1_score, roc_auc_score
import torch
import torch.nn.functional as F

from astro_features import AstroFeatureScaler
from config import KNOWN_CLASSES, OODConfig

# Clean pruned fusion signal set (100% buffer-only, zero k-NN needed!)
FINAL_BLOCK_SIGNALS: tuple[str, ...] = ("maha_final", "maha_l2_final", "maha_pcc_final", "vim_resid_final")
MID_BLOCK_SIGNALS: tuple[str, ...] = ("maha_mid",)
ASTRO_BLOCK_SIGNALS: tuple[str, ...] = ("astro_maha", "astro_maha_pcc_pred")
CORE_SIGNALS: tuple[str, ...] = FINAL_BLOCK_SIGNALS + MID_BLOCK_SIGNALS + ASTRO_BLOCK_SIGNALS
DIAGNOSTIC_SIGNALS: tuple[str, ...] = ("gmm_pcc_l2",)
ALL_COMPUTED_SIGNALS: tuple[str, ...] = CORE_SIGNALS + DIAGNOSTIC_SIGNALS

DEFAULT_BLOCK_WEIGHTS_SINGLE: dict[str, float] = {"B_final": 0.80, "B_mid": 0.10, "B_astro": 0.10}
DEFAULT_BLOCK_WEIGHTS_ENS: dict[str, float] = {"B_final": 0.75, "B_mid": 0.08, "B_astro": 0.09, "B_disagree": 0.08}


# ---------------------------------------------------------------------------
# Basic Calibration & Linear Algebra Helpers
# ---------------------------------------------------------------------------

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


def cross_model_disagreement(probs_list: Sequence[np.ndarray]) -> np.ndarray:
    """Temperature-calibrated Jensen-Shannon divergence across M >= 2 models (`ens_jsd_cal`)."""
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


def fit_shrinkage_precision(centered: np.ndarray, method: str = "lw") -> np.ndarray:
    """Fast BLAS Ledoit-Wolf or OAS shrinkage precision matrix (strictly positive definite)."""
    x = np.asarray(centered, dtype=np.float64)
    n, d = x.shape
    emp_cov = (x.T @ x) / float(max(n, 1))
    mu = float(np.trace(emp_cov)) / float(d)
    tr_s2 = float(np.sum(emp_cov * emp_cov))

    if method == "oas":
        tr_s = mu * d
        num = (1.0 - 2.0 / d) * tr_s2 + tr_s * tr_s
        den = (n + 1.0 - 2.0 / d) * (tr_s2 - (tr_s * tr_s) / d)
        shrink = 1.0 if den <= 1e-18 else float(np.clip(num / den, 0.0, 1.0))
    else:
        delta = max(tr_s2 - d * mu * mu, 0.0)
        sq_norms = np.sum(x * x, axis=1)
        beta = max((float(np.sum(sq_norms * sq_norms)) / float(n) - tr_s2) / float(n), 0.0)
        shrink = 1.0 if delta <= 1e-18 else float(np.clip(beta / delta, 0.0, 1.0))

    shrunk = (1.0 - shrink) * emp_cov
    shrunk.flat[:: d + 1] += shrink * mu + max(mu * 1e-6, 1e-9)
    eigvals, eigvecs = np.linalg.eigh(shrunk)
    eigvals = np.maximum(eigvals, max(mu * 1e-6, 1e-9))
    return (eigvecs * (1.0 / eigvals)) @ eigvecs.T


def _maha_min_shared(x: np.ndarray, means: np.ndarray, prec: np.ndarray) -> np.ndarray:
    sq = np.empty((len(x), len(means)), dtype=np.float64)
    for c in range(len(means)):
        diff = x - means[c]
        sq[:, c] = np.sum((diff @ prec) * diff, axis=1)
    return np.sqrt(np.maximum(sq.min(axis=1), 0.0))


# ---------------------------------------------------------------------------
# Global Rank-Probit Calibrator with Smooth Upper/Lower Tail Extrapolation
# ---------------------------------------------------------------------------

@dataclass
class RankProbitCalibrator:
    """Outlier-proof global Rank-Probit + smooth upper/lower tail extrapolation."""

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
        return cls(
            grid_x=qx.astype(np.float32),
            grid_z=qz.astype(np.float32),
            q_lo=q01,
            q_hi=q99,
            z_lo=z_lo,
            z_hi=z_hi,
            slope_lo=slope_lo,
            slope_hi=slope_hi,
        )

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
            grid_x=np.asarray(grid_x, dtype=np.float32),
            grid_z=np.asarray(grid_z, dtype=np.float32),
            q_lo=float(m[0]),
            q_hi=float(m[1]),
            z_lo=float(m[2]),
            z_hi=float(m[3]),
            slope_lo=float(m[4]),
            slope_hi=float(m[5]),
        )


# ---------------------------------------------------------------------------
# Strictly Inductive Pure-Geometry + Classical Physics Detector
# ---------------------------------------------------------------------------

class CompactOODDetector:
    """Derives covariances, subspaces, per-class astro precisions, and 2-component L2 GMM strictly from training features."""

    def __init__(self, num_classes: int = 5, cfg: OODConfig = OODConfig(), fit_gmm: bool = True) -> None:
        self.num_classes = int(num_classes)
        self.cfg = cfg
        self.fit_gmm = bool(fit_gmm)

        # Final embedding geometry
        self.f_means: np.ndarray | None = None
        self.f_prec: np.ndarray | None = None
        self.f_means_l2: np.ndarray | None = None
        self.f_prec_l2: np.ndarray | None = None
        self.f_pcc_precs: list[np.ndarray] | None = None
        self.vim_origin: np.ndarray | None = None
        self.vim_basis: np.ndarray | None = None

        # Diagnostic 2-component per-class GMM on L2(emb_final)
        self.gmm_means_l2: list[np.ndarray] | None = None  # list of (2, D) per class
        self.gmm_precs_l2: list[np.ndarray] | None = None  # per-class LW precision on within-subcluster residuals

        # Intermediate layer geometry
        self.m_means: np.ndarray | None = None
        self.m_prec: np.ndarray | None = None

        # Classical 40-D astrophysical geometry (shared + per-class LW precision)
        self.astro_scaler: AstroFeatureScaler | None = None
        self.a_means: np.ndarray | None = None
        self.a_prec: np.ndarray | None = None
        self.a_pcc_precs: list[np.ndarray] | None = None

    def fit(
        self,
        train_emb_final: np.ndarray,
        train_emb_mid: np.ndarray,
        train_labels: np.ndarray,
        train_astro: np.ndarray,
        astro_scaler: AstroFeatureScaler | None = None,
    ) -> "CompactOODDetector":
        xf = np.asarray(train_emb_final, dtype=np.float64)
        xm = np.asarray(train_emb_mid, dtype=np.float64)
        y = np.asarray(train_labels, dtype=np.int64)
        n, df = xf.shape

        # 1. Shared LW Mahalanobis on emb_final
        self.f_means = np.stack([xf[y == c].mean(axis=0) for c in range(self.num_classes)], axis=0)
        self.f_prec = fit_shrinkage_precision(xf - self.f_means[y], method="lw")

        # 2. Shared LW Mahalanobis on L2(emb_final)
        xf_l2 = _l2_normalize(xf)
        self.f_means_l2 = np.stack([xf_l2[y == c].mean(axis=0) for c in range(self.num_classes)], axis=0)
        self.f_prec_l2 = fit_shrinkage_precision(xf_l2 - self.f_means_l2[y], method="lw")

        # 3. Per-Class OAS Shrinkage Mahalanobis on emb_final
        self.f_pcc_precs = []
        for c in range(self.num_classes):
            sub = xf[y == c] - self.f_means[c]
            self.f_pcc_precs.append(fit_shrinkage_precision(sub, method="oas") if len(sub) >= 16 else self.f_prec)

        # 4. Pure ViM Orthogonal Residual Subspace on emb_final
        self.vim_origin = xf.mean(axis=0)
        xc = xf - self.vim_origin[None, :]
        cov = (xc.T @ xc) / float(max(1, n - 1))
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        eigvecs = eigvecs[:, order]
        cum = np.cumsum(eigvals) / max(float(eigvals.sum()), 1e-12)
        r = min(max(int(np.searchsorted(cum, self.cfg.vim_var_ratio) + 1), min(24, df // 4)), df // 2)
        self.vim_basis = eigvecs[:, :r]

        # 5. Diagnostic 2-component per-class GMM on L2(emb_final) with LW covariance regularization
        if self.fit_gmm:
            g_means, g_precs = [], []
            for c in range(self.num_classes):
                sub_l2 = xf_l2[y == c]
                if len(sub_l2) >= 24:
                    km = KMeans(n_clusters=2, n_init=5, random_state=42 + c).fit(sub_l2)
                    centers = km.cluster_centers_.astype(np.float64)
                    res = sub_l2 - centers[km.labels_]
                    prec_c = fit_shrinkage_precision(res, method="lw")
                else:
                    centers = np.repeat(self.f_means_l2[c : c + 1], 2, axis=0)
                    prec_c = self.f_prec_l2
                g_means.append(centers)
                g_precs.append(prec_c)
            self.gmm_means_l2 = g_means
            self.gmm_precs_l2 = g_precs

        # 6. Intermediate layer OAS Mahalanobis
        self.m_means = np.stack([xm[y == c].mean(axis=0) for c in range(self.num_classes)], axis=0)
        self.m_prec = fit_shrinkage_precision(xm - self.m_means[y], method="oas")

        # 7. Classical 40-D Astro features (Yeo-Johnson scaled): shared + per-class LW precision
        self.astro_scaler = astro_scaler if astro_scaler is not None else AstroFeatureScaler.fit(train_astro)
        xa = self.astro_scaler.transform(train_astro).astype(np.float64)
        self.a_means = np.stack([xa[y == c].mean(axis=0) for c in range(self.num_classes)], axis=0)
        self.a_prec = fit_shrinkage_precision(xa - self.a_means[y], method="lw")
        self.a_pcc_precs = []
        for c in range(self.num_classes):
            sub_a = xa[y == c] - self.a_means[c]
            self.a_pcc_precs.append(fit_shrinkage_precision(sub_a, method="lw") if len(sub_a) >= 20 else self.a_prec)
        return self

    def score(
        self,
        emb_final: np.ndarray,
        emb_mid: np.ndarray,
        astro: np.ndarray,
        pred_cls: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Compute core + diagnostic strictly inductive OOD signals (HIGHER = MORE OOD)."""
        assert self.f_means is not None and self.f_prec is not None
        assert self.f_means_l2 is not None and self.f_prec_l2 is not None
        assert self.f_pcc_precs is not None and self.vim_origin is not None and self.vim_basis is not None
        assert self.m_means is not None and self.m_prec is not None
        assert self.astro_scaler is not None and self.a_means is not None and self.a_prec is not None and self.a_pcc_precs is not None

        xf = np.asarray(emb_final, dtype=np.float64)
        xf_l2 = _l2_normalize(xf)
        xm = np.asarray(emb_mid, dtype=np.float64)
        xa = self.astro_scaler.transform(astro).astype(np.float64)
        yhat = np.asarray(pred_cls, dtype=np.int64)
        n = len(xf)

        # Final block signals
        maha_final = _maha_min_shared(xf, self.f_means, self.f_prec)
        maha_l2_final = _maha_min_shared(xf_l2, self.f_means_l2, self.f_prec_l2)
        pcc_sq = np.empty((n, self.num_classes), dtype=np.float64)
        for c in range(self.num_classes):
            diff = xf - self.f_means[c]
            pcc_sq[:, c] = np.sum((diff @ self.f_pcc_precs[c]) * diff, axis=1)
        maha_pcc_final = np.sqrt(np.maximum(pcc_sq.min(axis=1), 0.0))

        xc = xf - self.vim_origin[None, :]
        proj = (xc @ self.vim_basis) @ self.vim_basis.T
        vim_resid_final = np.linalg.norm(xc - proj, axis=-1)

        # Mid block signal
        maha_mid = _maha_min_shared(xm, self.m_means, self.m_prec)

        # Astro block signals: shared min-class + predicted-class per-class LW Mahalanobis
        astro_maha = _maha_min_shared(xa, self.a_means, self.a_prec)
        astro_pcc_sq = np.empty(n, dtype=np.float64)
        for c in range(self.num_classes):
            mask = yhat == c
            if np.any(mask):
                diff = xa[mask] - self.a_means[c]
                astro_pcc_sq[mask] = np.sum((diff @ self.a_pcc_precs[c]) * diff, axis=1)
        astro_maha_pcc_pred = np.sqrt(np.maximum(astro_pcc_sq, 0.0))

        out = {
            "maha_final": maha_final,
            "maha_l2_final": maha_l2_final,
            "maha_pcc_final": maha_pcc_final,
            "vim_resid_final": vim_resid_final,
            "maha_mid": maha_mid,
            "astro_maha": astro_maha,
            "astro_maha_pcc_pred": astro_maha_pcc_pred,
        }

        # Diagnostic 2-component per-class GMM on L2(emb_final): min_{c,k} d_maha(x_l2, mu_{c,k}, Sigma_c)
        if self.gmm_means_l2 is not None and self.gmm_precs_l2 is not None:
            gmm_sq = np.empty((n, self.num_classes * 2), dtype=np.float64)
            col = 0
            for c in range(self.num_classes):
                prec_c = self.gmm_precs_l2[c]
                for k in range(2):
                    diff = xf_l2 - self.gmm_means_l2[c][k]
                    gmm_sq[:, col] = np.sum((diff @ prec_c) * diff, axis=1)
                    col += 1
            out["gmm_pcc_l2"] = np.sqrt(np.maximum(gmm_sq.min(axis=1), 0.0))

        return out


# ---------------------------------------------------------------------------
# 3-Block Semantic Pooling Helpers (fit strictly on ID val/OOF!)
# ---------------------------------------------------------------------------

def build_semantic_blocks(
    per_model_id: dict[str, dict[str, np.ndarray]],
    per_model_qry: dict[str, dict[str, np.ndarray]],
    model_names: Sequence[str],
    id_disagree: np.ndarray | None = None,
    qry_disagree: np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, RankProbitCalibrator]]:
    """Calibrate every atomic signal via Global Rank-Probit on ID data and pool into semantic blocks.

    Returns:
      id_blocks:  dict with B_final, B_mid, B_astro [, B_disagree]
      qry_blocks: dict with B_final, B_mid, B_astro [, B_disagree]
      calibrators: dict mapping flat key -> fitted RankProbitCalibrator (for bank export)
    """
    cals: dict[str, RankProbitCalibrator] = {}
    id_final_parts, qry_final_parts = [], []
    id_mid_parts, qry_mid_parts = [], []

    for m in model_names:
        for s in FINAL_BLOCK_SIGNALS:
            key = f"{m}:{s}"
            cal = RankProbitCalibrator.fit(per_model_id[m][s])
            cals[key] = cal
            id_final_parts.append(cal.transform(per_model_id[m][s]))
            qry_final_parts.append(cal.transform(per_model_qry[m][s]))
        for s in MID_BLOCK_SIGNALS:
            key = f"{m}:{s}"
            cal = RankProbitCalibrator.fit(per_model_id[m][s])
            cals[key] = cal
            id_mid_parts.append(cal.transform(per_model_id[m][s]))
            qry_mid_parts.append(cal.transform(per_model_qry[m][s]))

    # Astro block is shared across models (depends only on image + ensemble predicted class y_hat)
    m0 = model_names[0]
    id_astro_parts, qry_astro_parts = [], []
    for s in ASTRO_BLOCK_SIGNALS:
        cal = RankProbitCalibrator.fit(per_model_id[m0][s])
        cals[s] = cal
        id_astro_parts.append(cal.transform(per_model_id[m0][s]))
        qry_astro_parts.append(cal.transform(per_model_qry[m0][s]))

    id_blocks = {
        "B_final": np.mean(id_final_parts, axis=0),
        "B_mid": np.mean(id_mid_parts, axis=0),
        "B_astro": np.mean(id_astro_parts, axis=0),
    }
    qry_blocks = {
        "B_final": np.mean(qry_final_parts, axis=0),
        "B_mid": np.mean(qry_mid_parts, axis=0),
        "B_astro": np.mean(qry_astro_parts, axis=0),
    }

    if len(model_names) >= 2 and id_disagree is not None and qry_disagree is not None:
        cal_d = RankProbitCalibrator.fit(id_disagree)
        cals["ens_jsd_cal"] = cal_d
        id_blocks["B_disagree"] = cal_d.transform(id_disagree)
        qry_blocks["B_disagree"] = cal_d.transform(qry_disagree)

    return id_blocks, qry_blocks, cals


# ---------------------------------------------------------------------------
# Exact U × K Metric & Robust Constrained Block LOCO Optimizer
# ---------------------------------------------------------------------------

def compute_u_k_score(y_true: np.ndarray, y_pred: np.ndarray, num_known_classes: int) -> dict[str, float]:
    unk = int(num_known_classes)
    u_f1 = float(f1_score(y_true == unk, y_pred == unk, zero_division=0))
    k_f1 = float(f1_score(y_true, y_pred, labels=list(range(num_known_classes)), average="macro", zero_division=0))
    return {"U": u_f1, "K": k_f1, "score": u_f1 * k_f1}


def compute_weighted_u_k_at_prior(
    id_scores: np.ndarray,
    ood_scores: np.ndarray,
    id_preds: np.ndarray,
    id_labels: np.ndarray,
    ood_preds: np.ndarray,
    threshold: float,
    num_known_classes: int,
    ood_prior: float = 0.28,
) -> dict[str, float]:
    n_id, n_ood = len(id_scores), len(ood_scores)
    if n_id == 0 or n_ood == 0:
        return {"U": 0.0, "K": 0.0, "score": 0.0, "ood_recall": 0.0, "id_accept_rate": 0.0}
    w_id = (1.0 - float(ood_prior)) / float(n_id)
    w_ood = float(ood_prior) / float(n_ood)

    id_unk = id_scores > threshold
    ood_unk = ood_scores > threshold

    tp_u = w_ood * float(np.sum(ood_unk))
    fp_u = w_id * float(np.sum(id_unk))
    fn_u = w_ood * float(np.sum(~ood_unk))
    u_f1 = (2.0 * tp_u / (2.0 * tp_u + fp_u + fn_u)) if (2.0 * tp_u + fp_u + fn_u) > 0 else 0.0

    id_osr = np.where(id_unk, num_known_classes, id_preds)
    ood_osr = np.where(ood_unk, num_known_classes, ood_preds)
    f1s = []
    for c in range(num_known_classes):
        tp = w_id * float(np.sum((id_labels == c) & (id_osr == c)))
        fn = w_id * float(np.sum((id_labels == c) & (id_osr != c)))
        fp = w_id * float(np.sum((id_labels != c) & (id_osr == c))) + w_ood * float(np.sum(ood_osr == c))
        denom = 2.0 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    k_f1 = float(np.mean(f1s))
    return {
        "U": float(u_f1),
        "K": float(k_f1),
        "score": float(u_f1 * k_f1),
        "ood_recall": float(np.mean(ood_unk)),
        "id_accept_rate": float(np.mean(~id_unk)),
    }


def estimate_implied_u_k_from_tail(
    val_scores: np.ndarray,
    test_scores: np.ndarray,
    id_quantile: float,
    ood_prior: float,
    closed_acc: float = 0.98,
) -> dict[str, float]:
    tau = float(np.quantile(val_scores, id_quantile))
    fpr_id = float(np.mean(val_scores > tau))
    pred_unk = float(np.mean(test_scores > tau))
    tpr_ood = float(np.clip((pred_unk - (1.0 - ood_prior) * fpr_id) / max(ood_prior, 1e-6), 0.0, 1.0))
    tp_u = ood_prior * tpr_ood
    fp_u = (1.0 - ood_prior) * fpr_id
    fn_u = ood_prior * (1.0 - tpr_ood)
    u_f1 = 2.0 * tp_u / max(2.0 * tp_u + fp_u + fn_u, 1e-12)
    tp_k = (1.0 - ood_prior) * (1.0 - fpr_id) * closed_acc
    fn_k = (1.0 - ood_prior) * (1.0 - (1.0 - fpr_id) * closed_acc)
    fp_k = (1.0 - ood_prior) * (1.0 - fpr_id) * (1.0 - closed_acc) + ood_prior * (1.0 - tpr_ood)
    k_f1 = 2.0 * tp_k / max(2.0 * tp_k + fp_k + fn_k, 1e-12)
    return {"q": id_quantile, "pred_unk": pred_unk, "tpr_ood": tpr_ood, "U": u_f1, "K": k_f1, "score": u_f1 * k_f1}


def evaluate_loco_fold(
    id_scores: np.ndarray,
    ood_scores: np.ndarray,
    id_preds: np.ndarray,
    id_labels: np.ndarray,
    ood_preds: np.ndarray,
    num_known_classes: int,
    priors: Sequence[float] = (0.26, 0.28, 0.30, 0.32),
    q_min: float = 0.86,
    q_max: float = 0.93,
) -> dict[str, float]:
    y_bin = np.concatenate([np.zeros(len(id_scores)), np.ones(len(ood_scores))])
    auroc = float(roc_auc_score(y_bin, np.concatenate([id_scores, ood_scores])))
    tau95 = float(np.quantile(id_scores, 0.95))
    fpr95 = float(np.mean(ood_scores <= tau95))
    closed_acc = float(np.mean(id_preds == id_labels))

    q_grid = np.linspace(q_min, q_max, 15)
    best_sc, best_q, best_ref = -1.0, 0.88, {}
    ref_p = min(priors, key=lambda x: abs(x - 0.28))
    for q in q_grid:
        tau = float(np.quantile(id_scores, q))
        res = {
            p: compute_weighted_u_k_at_prior(id_scores, ood_scores, id_preds, id_labels, ood_preds, tau, num_known_classes, p)
            for p in priors
        }
        msc = float(np.mean([r["score"] for r in res.values()]))
        if msc > best_sc:
            best_sc, best_q, best_ref = msc, float(q), res[ref_p]
    return {
        "closed_acc": closed_acc,
        "auroc": auroc,
        "fpr95": fpr95,
        "best_multi_prior_score": best_sc,
        "best_id_quantile": best_q,
        "U_ref": best_ref["U"],
        "K_ref": best_ref["K"],
    }


def optimize_loco_block_fusion(
    fold_blocks: list[tuple[dict[str, np.ndarray], dict[str, np.ndarray]]],
    fold_meta: list[dict[str, Any]],
    num_known_classes: int = 4,
    cfg: OODConfig = OODConfig(),
    agg_mode: str = "trimmed_mean",  # "median" or "trimmed_mean" (drops worst 1 fold to resist single pathological fold)
) -> tuple[dict[str, float], float, dict[str, float]]:
    """Deterministic constrained simplex grid search over semantic block weights (2-3 DOF).

    Inductive constraints:
      w_final >= 0.70, w_mid <= 0.15, w_astro <= 0.15 [, w_disagree <= 0.15], sum(w) == 1.
      q in [0.86, 0.93], priors = (0.26, 0.28, 0.30, 0.32).
    """
    has_dis = "B_disagree" in fold_blocks[0][0]
    step = 0.025
    w_mid_grid = np.round(np.arange(0.0, cfg.max_w_mid + 1e-9, step), 4)
    w_ast_grid = np.round(np.arange(0.0, cfg.max_w_astro + 1e-9, step), 4)
    w_dis_grid = np.round(np.arange(0.0, cfg.max_w_disagree + 1e-9, step), 4) if has_dis else np.array([0.0])
    q_grid = np.round(np.linspace(cfg.q_min, cfg.q_max, 15), 4)

    candidates: list[dict[str, float]] = []
    for wm in w_mid_grid:
        for wa in w_ast_grid:
            for wd in w_dis_grid:
                wf = round(1.0 - float(wm) - float(wa) - float(wd), 4)
                if wf >= cfg.min_w_final - 1e-6:
                    w = {"B_final": wf, "B_mid": float(wm), "B_astro": float(wa)}
                    if has_dis:
                        w["B_disagree"] = float(wd)
                    candidates.append(w)

    def _agg(vals: list[float]) -> float:
        arr = np.sort(np.asarray(vals, dtype=np.float64))
        if agg_mode == "median":
            return float(np.median(arr))
        # Trimmed mean dropping worst 1 fold (4 of 5 folds)
        return float(np.mean(arr[1:])) if len(arr) >= 3 else float(np.mean(arr))

    best_obj = -1.0
    best_mean = -1.0
    best_med = -1.0
    best_auc = -1.0
    best_q = 0.88
    best_w = candidates[0]

    for w in candidates:
        fold_s = []
        aucs = []
        for f_idx, (id_b, ood_b) in enumerate(fold_blocks):
            si = sum(w[k] * id_b[k] for k in w)
            so = sum(w[k] * ood_b[k] for k in w)
            aucs.append(float(roc_auc_score(np.r_[np.zeros(len(si)), np.ones(len(so))], np.r_[si, so])))
            fold_s.append((si, so))
        mean_auc = float(np.mean(aucs))

        for q in q_grid:
            per_fold_uk = []
            for f_idx, (si, so) in enumerate(fold_s):
                fm = fold_meta[f_idx]
                tau = float(np.quantile(si, q))
                sc = float(np.mean([
                    compute_weighted_u_k_at_prior(
                        si, so, fm["id_preds"], fm["id_labels"], fm["ood_preds"], tau, num_known_classes, p
                    )["score"]
                    for p in cfg.priors
                ]))
                per_fold_uk.append(sc)
            obj = _agg(per_fold_uk)
            if obj > best_obj + 1e-6 or (abs(obj - best_obj) <= 1e-6 and mean_auc > best_auc):
                best_obj = obj
                best_mean = float(np.mean(per_fold_uk))
                best_med = float(np.median(per_fold_uk))
                best_auc = mean_auc
                best_q = float(q)
                best_w = dict(w)

    summary = {
        "agg_mode": agg_mode,
        "robust_multi_prior_score": best_obj,
        "median_multi_prior_score": best_med,
        "mean_multi_prior_score": best_mean,
        "mean_auroc": best_auc,
        "best_id_quantile": best_q,
    }
    return best_w, best_q, summary


# ---------------------------------------------------------------------------
# Exempt Feature Bank Serialization (`weights/*bank*.safetensors`)
# ---------------------------------------------------------------------------

def save_train_bank(
    bank_path: Path,
    run_name: str,
    model_names: Sequence[str],
    train_labels: np.ndarray,
    train_astro: np.ndarray,
    astro_scaler: AstroFeatureScaler,
    per_model_bank: dict[str, dict[str, np.ndarray]],
    temperatures: dict[str, float],
    block_weights: dict[str, float],
    calibrators: dict[str, RankProbitCalibrator],
    id_quantile: float,
    tau: float,
    model_weights: dict[str, float] | None = None,
) -> None:
    """Save exempt training bank + Yeo-Johnson scaler + 3-Block Rank-Probit knots to .safetensors."""
    tensors: dict[str, np.ndarray] = {
        "train_labels": np.asarray(train_labels, dtype=np.int64),
        "train_astro": np.asarray(train_astro, dtype=np.float32),
        **astro_scaler.to_tensors(),
        "id_quantile": np.array([id_quantile], dtype=np.float32),
        "tau": np.array([tau], dtype=np.float32),
    }

    for idx, mname in enumerate(model_names):
        b = per_model_bank[mname]
        tensors[f"m{idx}_emb_final"] = np.asarray(b["emb_final"], dtype=np.float32)
        tensors[f"m{idx}_emb_mid"] = np.asarray(b["emb_mid"], dtype=np.float32)
        tensors[f"m{idx}_temperature"] = np.array([temperatures[mname]], dtype=np.float32)
        mw = 1.0 / len(model_names) if model_weights is None else float(model_weights.get(mname, 1.0))
        tensors[f"m{idx}_weight"] = np.array([mw], dtype=np.float32)

    blk_keys = sorted(block_weights.keys())
    for b_idx, bk in enumerate(blk_keys):
        tensors[f"blk_{b_idx}_weight"] = np.array([float(block_weights[bk])], dtype=np.float32)

    cal_keys = sorted(calibrators.keys())
    for c_idx, ck in enumerate(cal_keys):
        cal = calibrators[ck]
        tensors[f"cal_{c_idx}_grid_x"] = cal.grid_x
        tensors[f"cal_{c_idx}_grid_z"] = cal.grid_z
        tensors[f"cal_{c_idx}_meta"] = cal.to_meta_vec()

    metadata = {
        "schema": "v4_3block",
        "run_name": str(run_name),
        "model_names": ",".join(model_names),
        "block_keys": ",".join(blk_keys),
        "cal_keys": ",".join(cal_keys),
        "known_classes": ",".join(KNOWN_CLASSES),
    }
    bank_path.parent.mkdir(parents=True, exist_ok=True)
    save_safetensors_np(tensors, str(bank_path), metadata=metadata)


class InferenceOODEngine:
    """Strictly per-sample inductive 3-block OOD engine rebuilt in memory from `train_bank.safetensors`."""

    def __init__(self, bank_path: Path, cfg: OODConfig = OODConfig()) -> None:
        from safetensors import safe_open

        self.cfg = cfg
        with safe_open(str(bank_path), framework="numpy") as f:
            meta = f.metadata() or {}
        tensors = load_safetensors_np(str(bank_path))

        self.run_name: str = meta["run_name"]
        self.model_names: list[str] = [x for x in meta["model_names"].split(",") if x]
        self.block_keys: list[str] = [x for x in meta["block_keys"].split(",") if x]
        self.cal_keys: list[str] = [x for x in meta["cal_keys"].split(",") if x]
        self.id_quantile: float = float(tensors["id_quantile"][0])
        self.tau: float = float(tensors["tau"][0])

        train_labels = tensors["train_labels"]
        train_astro = tensors["train_astro"]
        astro_scaler = AstroFeatureScaler.from_tensors(tensors)

        self.detectors: dict[str, CompactOODDetector] = {}
        self.temperatures: dict[str, float] = {}
        self.model_weights: dict[str, float] = {}
        for idx, mname in enumerate(self.model_names):
            det = CompactOODDetector(num_classes=len(KNOWN_CLASSES), cfg=cfg, fit_gmm=False).fit(
                train_emb_final=tensors[f"m{idx}_emb_final"],
                train_emb_mid=tensors[f"m{idx}_emb_mid"],
                train_labels=train_labels,
                train_astro=train_astro,
                astro_scaler=astro_scaler,
            )
            self.detectors[mname] = det
            self.temperatures[mname] = float(tensors[f"m{idx}_temperature"][0])
            self.model_weights[mname] = float(tensors[f"m{idx}_weight"][0])

        self.block_weights: dict[str, float] = {
            bk: float(tensors[f"blk_{b_idx}_weight"][0]) for b_idx, bk in enumerate(self.block_keys)
        }
        self.calibrators: dict[str, RankProbitCalibrator] = {
            ck: RankProbitCalibrator.from_tensors(
                tensors[f"cal_{c_idx}_grid_x"],
                tensors[f"cal_{c_idx}_grid_z"],
                tensors[f"cal_{c_idx}_meta"],
            )
            for c_idx, ck in enumerate(self.cal_keys)
        }

    def score_batch(
        self,
        per_model_outputs: dict[str, dict[str, np.ndarray]],
        astro_batch: np.ndarray,
        tau_override: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Strictly per-sample inductive inference returning (pred_cls_idx, fused_ood_score, is_unknown)."""
        mw_sum = sum(self.model_weights[m] for m in self.model_names)
        probs_unweighted = [softmax_np(per_model_outputs[m]["logits"], self.temperatures[m]) for m in self.model_names]
        ens_probs = sum((self.model_weights[m] / mw_sum) * p for m, p in zip(self.model_names, probs_unweighted))
        pred_cls = ens_probs.argmax(axis=-1)

        raw_by_m = {
            m: self.detectors[m].score(per_model_outputs[m]["emb_final"], per_model_outputs[m]["emb_mid"], astro_batch, pred_cls)
            for m in self.model_names
        }

        final_parts, mid_parts = [], []
        for m in self.model_names:
            for s in FINAL_BLOCK_SIGNALS:
                final_parts.append(self.calibrators[f"{m}:{s}"].transform(raw_by_m[m][s]))
            for s in MID_BLOCK_SIGNALS:
                mid_parts.append(self.calibrators[f"{m}:{s}"].transform(raw_by_m[m][s]))

        m0 = self.model_names[0]
        astro_parts = [self.calibrators[s].transform(raw_by_m[m0][s]) for s in ASTRO_BLOCK_SIGNALS]

        blocks = {
            "B_final": np.mean(final_parts, axis=0),
            "B_mid": np.mean(mid_parts, axis=0),
            "B_astro": np.mean(astro_parts, axis=0),
        }
        if "B_disagree" in self.block_weights and len(self.model_names) >= 2 and "ens_jsd_cal" in self.calibrators:
            blocks["B_disagree"] = self.calibrators["ens_jsd_cal"].transform(cross_model_disagreement(probs_unweighted))

        fused = np.zeros(len(pred_cls), dtype=np.float64)
        used_w = 0.0
        for bk, bw in self.block_weights.items():
            if bw > 0.0 and bk in blocks:
                fused += bw * blocks[bk]
                used_w += bw
        fused /= max(used_w, 1e-12)

        thr = self.tau if tau_override is None else float(tau_override)
        return pred_cls, fused, fused > thr


def run_ood_sign_assertions() -> None:
    """Automated unit test verifying HIGHER = MORE OOD across all core + diagnostic signals."""
    rng = np.random.default_rng(7)
    k_cls, df, dm, da, n_per = 5, 48, 32, 40, 80
    cf, cm, ca = np.zeros((k_cls, df)), np.zeros((k_cls, dm)), np.zeros((k_cls, da))
    for c in range(k_cls):
        cf[c, c * 4 : (c + 1) * 4] = 5.0
        cm[c, c * 3 : (c + 1) * 3] = 4.0
        ca[c, c * 4 : (c + 1) * 4] = 3.0

    tr_f = np.concatenate([cf[c] + rng.normal(0, 0.3, (n_per, df)) * np.r_[np.ones(20), np.full(df - 20, 0.05)] for c in range(k_cls)])
    tr_m = np.concatenate([cm[c] + rng.normal(0, 0.3, (n_per, dm)) for c in range(k_cls)])
    tr_a = np.concatenate([ca[c] + rng.normal(0, 0.4, (n_per, da)) for c in range(k_cls)])
    tr_y = np.repeat(np.arange(k_cls), n_per)

    id_f = np.concatenate([cf[c] + rng.normal(0, 0.3, (25, df)) * np.r_[np.ones(20), np.full(df - 20, 0.05)] for c in range(k_cls)])
    id_m = np.concatenate([cm[c] + rng.normal(0, 0.3, (25, dm)) for c in range(k_cls)])
    id_a = np.concatenate([ca[c] + rng.normal(0, 0.4, (25, da)) for c in range(k_cls)])
    id_y = np.repeat(np.arange(k_cls), 25)

    ood_f = rng.normal(0, 0.5, (125, df))
    ood_f[:, 20:32] += 4.0
    ood_m = rng.normal(0, 0.6, (125, dm)) + 2.0
    ood_a = rng.normal(0, 0.6, (125, da)) + 2.5
    ood_y = rng.integers(0, k_cls, size=125)

    det = CompactOODDetector(num_classes=k_cls, fit_gmm=True).fit(tr_f, tr_m, tr_y, tr_a)
    id_s = det.score(id_f, id_m, id_a, id_y)
    ood_s = det.score(ood_f, ood_m, ood_a, ood_y)
    for k in ALL_COMPUTED_SIGNALS:
        assert k in id_s and np.all(np.isfinite(id_s[k])) and np.all(np.isfinite(ood_s[k])), f"Bad {k}"
        assert float(ood_s[k].mean()) > float(id_s[k].mean()), f"Sign violation in {k}: {ood_s[k].mean()} <= {id_s[k].mean()}"
        cal = RankProbitCalibrator.fit(id_s[k])
        assert float(cal.transform(ood_s[k]).mean()) > float(cal.transform(id_s[k]).mean())
