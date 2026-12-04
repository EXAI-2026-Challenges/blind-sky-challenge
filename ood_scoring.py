"""v2_norm5 Strictly Inductive OOD Engine (CL2N + Shrinkage + PCA-256 + ViM-CL2N + Center-CL2N + Astro).

STRICT INVARIANTS:
  - HIGHER score => MORE LIKELY `unknown` (OOD). LOWER => MORE LIKELY known (ID).
  - Strictly per-sample inductive (NEVER fits on test data).
  - ZERO LOCO, ZERO k-NN, ZERO RMDS, ZERO PerClassCalibrator, ZERO raw Z-scoring,
    ZERO un-normalized Maha/ViM, ZERO 1280-d per-class OAS.
  - B_norm5 (per model) = equal mean of Rank-Probit calibrated:
      1. cl2n_sh010      : maha_shrink(CL2N(emb_final), lam=0.10)
      2. l2_sh010        : maha_shrink(L2(emb_final), lam=0.10)
      3. cl2n_pca256     : pca_maha(CL2N(emb_final), k=256, lam=0.05)
      4. ctr_cl2n_pca256 : pca_maha(CL2N(emb_ctr), k=256, lam=0.05)
      5. vim_cl2n_k256   : vim_cl2n(CL2N(emb_final), k=256)
  - B_astro = 0.5 * RP(astro_maha) + 0.5 * RP(astro_maha_pcc_pred)
  - Single-model fusion : 0.95 * B_norm5 + 0.05 * B_astro
  - Hybrid 2-model      : 0.82 * B_norm5(zoobot) + 0.08 * B_norm5(micro_6ch) + 0.05 * RP(ens_jsd_cal) + 0.05 * B_astro
  - Smoothed val threshold: tau(q) = mean(quantile(val_fused, [q-0.005, q, q+0.005]))
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file as load_safetensors_np, save_file as save_safetensors_np
from scipy.optimize import minimize_scalar
from scipy.stats import norm
import torch
import torch.nn.functional as F

from astro_features import AstroFeatureScaler
from config import KNOWN_CLASSES, OODConfig

NORM5_SIGNALS: tuple[str, ...] = (
    "cl2n_sh010",
    "l2_sh010",
    "cl2n_pca256",
    "ctr_cl2n_pca256",
    "vim_cl2n_k256",
)
ASTRO_SIGNALS: tuple[str, ...] = ("astro_maha", "astro_maha_pcc_pred")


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
    """Strictly per-sample Jensen-Shannon divergence across temperature-calibrated model probs."""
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
    """Strictly val-only smoothed quantile threshold reducing N_val=1500 order-statistic noise."""
    qs = np.clip([q - 0.005, q, q + 0.005], 0.001, 0.999)
    return float(np.mean(np.quantile(np.asarray(val_scores, dtype=np.float64), qs)))


def _fixed_shrink_precision(centered: np.ndarray, lam: float) -> np.ndarray:
    """Exact shrunk pooled precision: Sigma_reg = (1 - lam) * Sigma + lam * (tr(Sigma)/d) * I."""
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


def _lw_precision(centered: np.ndarray) -> np.ndarray:
    """Fast exact Ledoit-Wolf precision matrix (for 40-D astrophysical descriptors)."""
    x = np.asarray(centered, dtype=np.float64)
    n, d = x.shape
    cov = (x.T @ x) / float(max(n, 1))
    mu = float(np.trace(cov)) / float(d)
    tr_s2 = float(np.sum(cov * cov))
    delta = max(tr_s2 - d * mu * mu, 0.0)
    sq_norms = np.sum(x * x, axis=1)
    beta = max((float(np.sum(sq_norms * sq_norms)) / float(n) - tr_s2) / float(n), 0.0)
    shrink = 1.0 if delta <= 1e-18 else float(np.clip(beta / delta, 0.0, 1.0))
    return _fixed_shrink_precision(x, shrink)


def _fit_pca_basis(x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Fit top-k PCA basis strictly on train matrix X -> returns (mean_0, B_k of shape (D, k_eff))."""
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


@dataclass
class RankProbitCalibrator:
    """Outlier-proof Global Rank-Probit + smooth linear upper/lower tail extrapolation."""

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
# Per-Backbone `v2_norm5` Detector & Shared 40-D Astro Detector
# ---------------------------------------------------------------------------

class Norm5BackboneDetector:
    """Computes the 5 denoised normalized geometry signals strictly from train (emb_final, emb_ctr)."""

    def __init__(self, num_classes: int = 5, cfg: OODConfig = OODConfig()) -> None:
        self.num_classes = int(num_classes)
        self.cfg = cfg

        self.mu_global_f: np.ndarray | None = None
        self.mu_global_c: np.ndarray | None = None
        # 1. cl2n_sh010
        self.cl2n_means: np.ndarray | None = None
        self.cl2n_prec: np.ndarray | None = None
        # 2. l2_sh010
        self.l2_means: np.ndarray | None = None
        self.l2_prec: np.ndarray | None = None
        # 3 & 5. cl2n_pca256 + vim_cl2n_k256 (share exact PCA basis on CL2N(emb_final))
        self.cl2n_pca_mu0: np.ndarray | None = None
        self.cl2n_pca_basis: np.ndarray | None = None
        self.cl2n_pca_means: np.ndarray | None = None
        self.cl2n_pca_prec: np.ndarray | None = None
        # 4. ctr_cl2n_pca256
        self.ctr_pca_mu0: np.ndarray | None = None
        self.ctr_pca_basis: np.ndarray | None = None
        self.ctr_pca_means: np.ndarray | None = None
        self.ctr_pca_prec: np.ndarray | None = None

    def fit(self, train_emb_final: np.ndarray, train_emb_ctr: np.ndarray, train_labels: np.ndarray) -> "Norm5BackboneDetector":
        xf = np.asarray(train_emb_final, dtype=np.float64)
        xc = np.asarray(train_emb_ctr, dtype=np.float64)
        y = np.asarray(train_labels, dtype=np.int64)
        k_cls = self.num_classes

        self.mu_global_f = xf.mean(axis=0)
        self.mu_global_c = xc.mean(axis=0)

        xf_cl2n = _l2_normalize(xf - self.mu_global_f[None, :])
        xf_l2 = _l2_normalize(xf)
        xc_cl2n = _l2_normalize(xc - self.mu_global_c[None, :])

        # 1. cl2n_sh010
        self.cl2n_means = np.stack([xf_cl2n[y == c].mean(axis=0) for c in range(k_cls)], axis=0)
        self.cl2n_prec = _fixed_shrink_precision(xf_cl2n - self.cl2n_means[y], self.cfg.shrink_lam_full)

        # 2. l2_sh010
        self.l2_means = np.stack([xf_l2[y == c].mean(axis=0) for c in range(k_cls)], axis=0)
        self.l2_prec = _fixed_shrink_precision(xf_l2 - self.l2_means[y], self.cfg.shrink_lam_full)

        # 3 & 5. cl2n_pca256 + vim_cl2n_k256 (k = min(256, d // 2) -> 256 for 1280d/640d, 192 for 384d)
        k_f = min(self.cfg.pca_k, xf_cl2n.shape[1] // 2)
        self.cl2n_pca_mu0, self.cl2n_pca_basis = _fit_pca_basis(xf_cl2n, k_f)
        zf = (xf_cl2n - self.cl2n_pca_mu0[None, :]) @ self.cl2n_pca_basis
        self.cl2n_pca_means = np.stack([zf[y == c].mean(axis=0) for c in range(k_cls)], axis=0)
        self.cl2n_pca_prec = _fixed_shrink_precision(zf - self.cl2n_pca_means[y], self.cfg.shrink_lam_pca)

        # 4. ctr_cl2n_pca256
        k_c = min(self.cfg.pca_k, xc_cl2n.shape[1] // 2)
        self.ctr_pca_mu0, self.ctr_pca_basis = _fit_pca_basis(xc_cl2n, k_c)
        zc = (xc_cl2n - self.ctr_pca_mu0[None, :]) @ self.ctr_pca_basis
        self.ctr_pca_means = np.stack([zc[y == c].mean(axis=0) for c in range(k_cls)], axis=0)
        self.ctr_pca_prec = _fixed_shrink_precision(zc - self.ctr_pca_means[y], self.cfg.shrink_lam_pca)
        return self

    def score(self, emb_final: np.ndarray, emb_ctr: np.ndarray) -> dict[str, np.ndarray]:
        assert self.mu_global_f is not None and self.mu_global_c is not None
        assert self.cl2n_means is not None and self.cl2n_prec is not None
        assert self.l2_means is not None and self.l2_prec is not None
        assert self.cl2n_pca_mu0 is not None and self.cl2n_pca_basis is not None
        assert self.cl2n_pca_means is not None and self.cl2n_pca_prec is not None
        assert self.ctr_pca_mu0 is not None and self.ctr_pca_basis is not None
        assert self.ctr_pca_means is not None and self.ctr_pca_prec is not None

        xf = np.asarray(emb_final, dtype=np.float64)
        xc = np.asarray(emb_ctr, dtype=np.float64)

        xf_cl2n = _l2_normalize(xf - self.mu_global_f[None, :])
        xf_l2 = _l2_normalize(xf)
        xc_cl2n = _l2_normalize(xc - self.mu_global_c[None, :])

        # 1 & 2
        cl2n_sh010 = _maha_min(xf_cl2n, self.cl2n_means, self.cl2n_prec)
        l2_sh010 = _maha_min(xf_l2, self.l2_means, self.l2_prec)

        # 3 & 5: single PCA projection on CL2N(emb_final)
        df_c = xf_cl2n - self.cl2n_pca_mu0[None, :]
        zf = df_c @ self.cl2n_pca_basis
        cl2n_pca256 = _maha_min(zf, self.cl2n_pca_means, self.cl2n_pca_prec)
        vim_cl2n_k256 = np.linalg.norm(df_c - (zf @ self.cl2n_pca_basis.T), axis=-1)

        # 4: PCA projection on CL2N(emb_ctr)
        zc = (xc_cl2n - self.ctr_pca_mu0[None, :]) @ self.ctr_pca_basis
        ctr_cl2n_pca256 = _maha_min(zc, self.ctr_pca_means, self.ctr_pca_prec)

        return {
            "cl2n_sh010": cl2n_sh010,
            "l2_sh010": l2_sh010,
            "cl2n_pca256": cl2n_pca256,
            "ctr_cl2n_pca256": ctr_cl2n_pca256,
            "vim_cl2n_k256": vim_cl2n_k256,
        }


class AstroOODDetector:
    """Classical 40-D astrophysical descriptor detector: shared + predicted-class LW Mahalanobis."""

    def __init__(self, num_classes: int = 5) -> None:
        self.num_classes = int(num_classes)
        self.scaler: AstroFeatureScaler | None = None
        self.means: np.ndarray | None = None
        self.shared_prec: np.ndarray | None = None
        self.pcc_precs: list[np.ndarray] | None = None

    def fit(self, train_astro: np.ndarray, train_labels: np.ndarray, scaler: AstroFeatureScaler | None = None) -> "AstroOODDetector":
        self.scaler = scaler if scaler is not None else AstroFeatureScaler.fit(train_astro)
        xa = self.scaler.transform(train_astro).astype(np.float64)
        y = np.asarray(train_labels, dtype=np.int64)
        self.means = np.stack([xa[y == c].mean(axis=0) for c in range(self.num_classes)], axis=0)
        self.shared_prec = _lw_precision(xa - self.means[y])
        self.pcc_precs = [
            _lw_precision(xa[y == c] - self.means[c]) if int((y == c).sum()) >= 20 else self.shared_prec
            for c in range(self.num_classes)
        ]
        return self

    def score(self, astro: np.ndarray, pred_cls: np.ndarray) -> dict[str, np.ndarray]:
        assert self.scaler is not None and self.means is not None and self.shared_prec is not None and self.pcc_precs is not None
        xa = self.scaler.transform(astro).astype(np.float64)
        yhat = np.asarray(pred_cls, dtype=np.int64)
        astro_maha = _maha_min(xa, self.means, self.shared_prec)
        pcc_sq = np.empty(len(xa), dtype=np.float64)
        for c in range(self.num_classes):
            mask = yhat == c
            if np.any(mask):
                diff = xa[mask] - self.means[c]
                pcc_sq[mask] = np.sum((diff @ self.pcc_precs[c]) * diff, axis=1)
        return {
            "astro_maha": astro_maha,
            "astro_maha_pcc_pred": np.sqrt(np.maximum(pcc_sq, 0.0)),
        }


# ---------------------------------------------------------------------------
# Analytical Implied U×K Diagnostic (Strict Val-vs-Test Tail)
# ---------------------------------------------------------------------------

def estimate_implied_u_k_from_tail(
    val_scores: np.ndarray,
    test_scores: np.ndarray,
    id_quantile: float,
    ood_prior: float,
    closed_acc: float = 0.98,
    use_smoothed_tau: bool = True,
) -> dict[str, float]:
    tau = smoothed_val_quantile(val_scores, id_quantile) if use_smoothed_tau else float(np.quantile(val_scores, id_quantile))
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
    return {"q": id_quantile, "tau": tau, "pred_unk": pred_unk, "tpr_ood": tpr_ood, "U": u_f1, "K": k_f1, "score": u_f1 * k_f1}


# ---------------------------------------------------------------------------
# Unified Single-Model / Hybrid Bank Serialization (`weights/<run>/train_bank.safetensors`)
# ---------------------------------------------------------------------------

def fit_and_save_v2_bank(
    bank_path: Path,
    run_name: str,
    model_specs: list[dict],
    per_model_train: dict[str, dict[str, np.ndarray]],
    per_model_val: dict[str, dict[str, np.ndarray]],
    train_labels: np.ndarray,
    val_labels: np.ndarray,
    train_astro: np.ndarray,
    val_astro: np.ndarray,
    cfg: OODConfig = OODConfig(),
) -> dict:
    """Fit temperatures, Norm5 detectors, Astro detector, Rank-Probit knots, and save exempt bank.

    `model_specs`: list of dicts with keys:
      `model_key`, `filename`, `img_size`, `in_chans`, `mean`, `std`, `asinh_alpha`, `logit_weight`, `ood_weight`.
    """
    n_models = len(model_specs)
    temperatures: dict[str, float] = {}
    val_probs_unw: list[np.ndarray] = []
    ens_val_probs = np.zeros((len(val_labels), len(KNOWN_CLASSES)), dtype=np.float64)
    lw_sum = sum(float(ms["logit_weight"]) for ms in model_specs)

    for ms in model_specs:
        mk = ms["model_key"]
        t = fit_temperature(per_model_val[mk]["logits"], val_labels)
        temperatures[mk] = t
        p = softmax_np(per_model_val[mk]["logits"], t)
        val_probs_unw.append(p)
        ens_val_probs += (float(ms["logit_weight"]) / lw_sum) * p

    val_preds = ens_val_probs.argmax(axis=-1)

    # Fit per-model Norm5 detectors strictly on train, score val, calibrate via Global Rank-Probit
    calibrators: dict[str, RankProbitCalibrator] = {}
    val_blocks: dict[str, np.ndarray] = {}
    for ms in model_specs:
        mk = ms["model_key"]
        det = Norm5BackboneDetector(len(KNOWN_CLASSES), cfg).fit(
            per_model_train[mk]["emb_final"], per_model_train[mk]["emb_ctr"], train_labels
        )
        vs = det.score(per_model_val[mk]["emb_final"], per_model_val[mk]["emb_ctr"])
        rp_parts = []
        for s in NORM5_SIGNALS:
            ck = f"{mk}:{s}"
            cal = RankProbitCalibrator.fit(vs[s])
            calibrators[ck] = cal
            rp_parts.append(cal.transform(vs[s]))
        val_blocks[f"B_norm5:{mk}"] = np.mean(rp_parts, axis=0)

    # Shared 40-D Astro block
    astro_scaler = AstroFeatureScaler.fit(train_astro)
    astro_det = AstroOODDetector(len(KNOWN_CLASSES)).fit(train_astro, train_labels, scaler=astro_scaler)
    va_astro_s = astro_det.score(val_astro, val_preds)
    astro_parts = []
    for s in ASTRO_SIGNALS:
        cal = RankProbitCalibrator.fit(va_astro_s[s])
        calibrators[s] = cal
        astro_parts.append(cal.transform(va_astro_s[s]))
    val_blocks["B_astro"] = np.mean(astro_parts, axis=0)

    # Fuse blocks with fixed inductive weights
    val_fused = np.zeros(len(val_labels), dtype=np.float64)
    if n_models == 1:
        mk0 = model_specs[0]["model_key"]
        astro_w = cfg.solo_astro_w
        dis_w = 0.0
        val_fused = cfg.solo_norm5_w * val_blocks[f"B_norm5:{mk0}"] + astro_w * val_blocks["B_astro"]
    else:
        astro_w = cfg.hybrid_astro_ood_w
        dis_w = cfg.hybrid_disagree_ood_w
        for ms in model_specs:
            mk = ms["model_key"]
            val_fused += float(ms["ood_weight"]) * val_blocks[f"B_norm5:{mk}"]
        dis_v = cross_model_jsd(val_probs_unw)
        cal_d = RankProbitCalibrator.fit(dis_v)
        calibrators["ens_jsd_cal"] = cal_d
        val_blocks["B_disagree"] = cal_d.transform(dis_v)
        val_fused += dis_w * val_blocks["B_disagree"] + astro_w * val_blocks["B_astro"]

    tau = smoothed_val_quantile(val_fused, cfg.default_id_quantile)

    # Pack everything into exempt train_bank.safetensors
    tensors: dict[str, np.ndarray] = {
        "train_labels": np.asarray(train_labels, dtype=np.int64),
        "train_astro": np.asarray(train_astro, dtype=np.float32),
        **astro_scaler.to_tensors(),
        "id_quantile": np.array([cfg.default_id_quantile], dtype=np.float32),
        "tau": np.array([tau], dtype=np.float32),
        "astro_weight": np.array([astro_w], dtype=np.float32),
        "disagree_weight": np.array([dis_w], dtype=np.float32),
    }

    for i, ms in enumerate(model_specs):
        mk = ms["model_key"]
        tensors[f"m{i}_emb_final"] = np.asarray(per_model_train[mk]["emb_final"], dtype=np.float32)
        tensors[f"m{i}_emb_ctr"] = np.asarray(per_model_train[mk]["emb_ctr"], dtype=np.float32)
        tensors[f"m{i}_temperature"] = np.array([temperatures[mk]], dtype=np.float32)
        tensors[f"m{i}_logit_weight"] = np.array([float(ms["logit_weight"])], dtype=np.float32)
        tensors[f"m{i}_ood_weight"] = np.array([float(ms["ood_weight"])], dtype=np.float32)
        tensors[f"m{i}_img_size"] = np.array([int(ms["img_size"])], dtype=np.int64)
        tensors[f"m{i}_in_chans"] = np.array([int(ms["in_chans"])], dtype=np.int64)
        tensors[f"m{i}_mean"] = np.asarray(ms["mean"], dtype=np.float32)
        tensors[f"m{i}_std"] = np.asarray(ms["std"], dtype=np.float32)
        tensors[f"m{i}_asinh_alpha"] = np.array([float(ms.get("asinh_alpha", 10.0))], dtype=np.float32)

    cal_keys = sorted(calibrators.keys())
    for c_idx, ck in enumerate(cal_keys):
        c = calibrators[ck]
        tensors[f"cal_{c_idx}_grid_x"] = c.grid_x
        tensors[f"cal_{c_idx}_grid_z"] = c.grid_z
        tensors[f"cal_{c_idx}_meta"] = c.to_meta_vec()

    metadata = {
        "schema": "v2_norm5",
        "run_name": str(run_name),
        "model_keys": ",".join(ms["model_key"] for ms in model_specs),
        "model_filenames": ",".join(ms["filename"] for ms in model_specs),
        "cal_keys": ",".join(cal_keys),
        "known_classes": ",".join(KNOWN_CLASSES),
    }
    bank_path.parent.mkdir(parents=True, exist_ok=True)
    save_safetensors_np(tensors, str(bank_path), metadata=metadata)
    return {
        "temperatures": temperatures,
        "val_preds": val_preds,
        "val_fused": val_fused,
        "val_blocks": val_blocks,
        "tau": tau,
        "id_quantile": cfg.default_id_quantile,
    }


class InferenceOODEngine:
    """Strictly per-sample inductive v2_norm5 OOD engine rebuilt in memory from `train_bank.safetensors`."""

    def __init__(self, bank_path: Path, cfg: OODConfig = OODConfig()) -> None:
        self.cfg = cfg
        with safe_open(str(bank_path), framework="numpy") as f:
            meta = f.metadata() or {}
        t = load_safetensors_np(str(bank_path))

        self.run_name: str = meta["run_name"]
        self.model_keys: list[str] = [x for x in meta["model_keys"].split(",") if x]
        self.model_filenames: list[str] = [x for x in meta["model_filenames"].split(",") if x]
        cal_keys = [x for x in meta["cal_keys"].split(",") if x]

        self.id_quantile: float = float(t["id_quantile"][0])
        self.tau: float = float(t["tau"][0])
        self.astro_weight: float = float(t["astro_weight"][0])
        self.disagree_weight: float = float(t["disagree_weight"][0])

        train_labels = t["train_labels"]
        train_astro = t["train_astro"]
        astro_scaler = AstroFeatureScaler.from_tensors(t)
        self.astro_det = AstroOODDetector(len(KNOWN_CLASSES)).fit(train_astro, train_labels, scaler=astro_scaler)

        self.model_meta: dict[str, dict] = {}
        self.detectors: dict[str, Norm5BackboneDetector] = {}
        for i, (mk, fn) in enumerate(zip(self.model_keys, self.model_filenames)):
            self.model_meta[mk] = {
                "filename": fn,
                "temperature": float(t[f"m{i}_temperature"][0]),
                "logit_weight": float(t[f"m{i}_logit_weight"][0]),
                "ood_weight": float(t[f"m{i}_ood_weight"][0]),
                "img_size": int(t[f"m{i}_img_size"][0]),
                "in_chans": int(t[f"m{i}_in_chans"][0]),
                "mean": tuple(float(v) for v in t[f"m{i}_mean"]),
                "std": tuple(float(v) for v in t[f"m{i}_std"]),
                "asinh_alpha": float(t[f"m{i}_asinh_alpha"][0]),
            }
            self.detectors[mk] = Norm5BackboneDetector(len(KNOWN_CLASSES), cfg).fit(
                t[f"m{i}_emb_final"], t[f"m{i}_emb_ctr"], train_labels
            )

        self.calibrators: dict[str, RankProbitCalibrator] = {
            ck: RankProbitCalibrator.from_tensors(t[f"cal_{i}_grid_x"], t[f"cal_{i}_grid_z"], t[f"cal_{i}_meta"])
            for i, ck in enumerate(cal_keys)
        }

    def score_batch(
        self,
        per_model_outputs: dict[str, dict[str, np.ndarray]],
        astro_batch: np.ndarray,
        tau_override: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Strictly per-sample inductive inference returning (pred_cls_idx, fused_ood_score, is_unknown)."""
        lw_sum = sum(self.model_meta[mk]["logit_weight"] for mk in self.model_keys)
        probs_unw = [
            softmax_np(per_model_outputs[mk]["logits"], self.model_meta[mk]["temperature"])
            for mk in self.model_keys
        ]
        ens_probs = sum(
            (self.model_meta[mk]["logit_weight"] / lw_sum) * p
            for mk, p in zip(self.model_keys, probs_unw)
        )
        pred_cls = ens_probs.argmax(axis=-1)

        fused = np.zeros(len(pred_cls), dtype=np.float64)
        for mk in self.model_keys:
            out = per_model_outputs[mk]
            raw = self.detectors[mk].score(out["emb_final"], out["emb_ctr"])
            b_n5 = np.mean([self.calibrators[f"{mk}:{s}"].transform(raw[s]) for s in NORM5_SIGNALS], axis=0)
            fused += self.model_meta[mk]["ood_weight"] * b_n5

        a_raw = self.astro_det.score(astro_batch, pred_cls)
        b_astro = np.mean([self.calibrators[s].transform(a_raw[s]) for s in ASTRO_SIGNALS], axis=0)
        fused += self.astro_weight * b_astro

        if len(self.model_keys) >= 2 and self.disagree_weight > 0.0 and "ens_jsd_cal" in self.calibrators:
            fused += self.disagree_weight * self.calibrators["ens_jsd_cal"].transform(cross_model_jsd(probs_unw))

        thr = self.tau if tau_override is None else float(tau_override)
        return pred_cls, fused, fused > thr


def run_ood_sign_assertions() -> None:
    """Verify HIGHER = MORE OOD across all v2_norm5 + astro + JSD signals."""
    rng = np.random.default_rng(19)
    k_cls, df, da, n_per = 5, 320, 40, 80
    cf, ca = np.zeros((k_cls, df)), np.zeros((k_cls, da))
    for c in range(k_cls):
        cf[c, c * 8 : (c + 1) * 8] = 5.0
        ca[c, c * 4 : (c + 1) * 4] = 3.0

    tr_f = np.concatenate([cf[c] + rng.normal(0, 0.3, (n_per, df)) * np.r_[np.ones(40), np.full(df - 40, 0.05)] for c in range(k_cls)])
    tr_c = tr_f * 0.9 + rng.normal(0, 0.05, tr_f.shape)
    tr_a = np.concatenate([ca[c] + rng.normal(0, 0.4, (n_per, da)) for c in range(k_cls)])
    tr_y = np.repeat(np.arange(k_cls), n_per)

    id_f = np.concatenate([cf[c] + rng.normal(0, 0.3, (25, df)) * np.r_[np.ones(40), np.full(df - 40, 0.05)] for c in range(k_cls)])
    id_c = id_f * 0.9 + rng.normal(0, 0.05, id_f.shape)
    id_a = np.concatenate([ca[c] + rng.normal(0, 0.4, (25, da)) for c in range(k_cls)])
    id_y = np.repeat(np.arange(k_cls), 25)

    ood_f = rng.normal(0, 0.5, (125, df))
    ood_f[:, 40:80] += 3.5
    ood_c = ood_f * 0.9 + rng.normal(0, 0.05, ood_f.shape)
    ood_a = rng.normal(0, 0.6, (125, da)) + 2.5
    ood_y = rng.integers(0, k_cls, size=125)

    det = Norm5BackboneDetector(k_cls, OODConfig(pca_k=64)).fit(tr_f, tr_c, tr_y)
    id_s, ood_s = det.score(id_f, id_c), det.score(ood_f, ood_c)
    for k in NORM5_SIGNALS:
        assert np.all(np.isfinite(id_s[k])) and np.all(np.isfinite(ood_s[k]))
        assert float(ood_s[k].mean()) > float(id_s[k].mean()), f"Sign violation in {k}"

    adet = AstroOODDetector(k_cls).fit(tr_a, tr_y)
    ia, oa = adet.score(id_a, id_y), adet.score(ood_a, ood_y)
    for k in ASTRO_SIGNALS:
        assert float(oa[k].mean()) > float(ia[k].mean()), f"Sign violation in {k}"
