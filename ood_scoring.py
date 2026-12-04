"""Plan B Strictly Inductive OOD Engine: base_log_odds + B_norm5(384d, k=192) + B_astro (Zero Test Peeking).

STRICT INVARIANTS:
  - HIGHER score => MORE LIKELY `unknown` (OOD). LOWER => MORE LIKELY known (ID).
  - Active 5-channel mask S_known is discovered STRICTLY from `train` labels.
  - Temperatures (T_10, T_5), Rank-Probit calibrators, and smoothed thresholds are fitted STRICTLY on holdout `val`.
  - 4 clean inductive fusions (all logged):
      * F_logodds_only : 1.00 * RP(base_log_odds)
      * F_70_30        : 0.70 * RP(base_log_odds) + 0.25 * B_norm5 + 0.05 * B_astro
      * F_50_50        : 0.50 * RP(base_log_odds) + 0.45 * B_norm5 + 0.05 * B_astro
      * F_norm5_only   : 0.95 * B_norm5 + 0.05 * B_astro
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
    "cl2n_pca192",
    "ctr_cl2n_pca192",
    "vim_cl2n_k192",
)
ASTRO_SIGNALS: tuple[str, ...] = ("astro_maha", "astro_maha_pcc_pred")
BASE_SIGNALS: tuple[str, ...] = ("base_log_odds", "base_unk_prob")
FUSION_NAMES: tuple[str, ...] = ("F_logodds_only", "F_70_30", "F_50_50", "F_norm5_only")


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


def discover_active_channels_from_train(train_logits_10: np.ndarray, train_labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Strictly train-only discovery of the 5 active channels S_known and 5x10 mean softmax matrix M."""
    p10 = softmax_np(train_logits_10, temperature=1.0)
    y = np.asarray(train_labels, dtype=np.int64)
    M = np.stack([p10[y == c].mean(axis=0) for c in range(len(KNOWN_CLASSES))], axis=0)
    map_5 = np.array([int(np.argmax(M[c])) for c in range(len(KNOWN_CLASSES))], dtype=np.int64)
    if len(set(map_5.tolist())) != len(KNOWN_CLASSES):
        raise RuntimeError(f"Active channels not distinct: map_5={map_5.tolist()}")
    return map_5, M


def compute_base_ood_signals(logits_10: np.ndarray, map_5: np.ndarray, T_10: float) -> dict[str, np.ndarray]:
    """Compute strictly per-sample base_log_odds & base_unk_prob (HIGHER = MORE OOD)."""
    p10 = softmax_np(logits_10, temperature=T_10)
    mask = np.zeros(p10.shape[1], dtype=bool)
    mask[np.asarray(map_5, dtype=np.int64)] = True
    p_known = np.clip(p10[:, mask].sum(axis=1), 0.0, 1.0)
    p_unk = np.clip(1.0 - p_known, 0.0, 1.0)
    log_odds = np.log((p_unk + 1e-6) / (p_known + 1e-6))
    return {"base_log_odds": log_odds.astype(np.float64), "base_unk_prob": p_unk.astype(np.float64)}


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


def _lw_precision(centered: np.ndarray) -> np.ndarray:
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


class Norm5BackboneDetector:
    """5 denoised normalized geometry signals on 384-d emb_final & emb_ctr (k=192)."""

    def __init__(self, num_classes: int = 5, cfg: OODConfig = OODConfig()) -> None:
        self.num_classes = int(num_classes)
        self.cfg = cfg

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

        self.cl2n_means = np.stack([xf_cl2n[y == c].mean(axis=0) for c in range(k_cls)], axis=0)
        self.cl2n_prec = _fixed_shrink_precision(xf_cl2n - self.cl2n_means[y], self.cfg.shrink_lam_full)

        self.l2_means = np.stack([xf_l2[y == c].mean(axis=0) for c in range(k_cls)], axis=0)
        self.l2_prec = _fixed_shrink_precision(xf_l2 - self.l2_means[y], self.cfg.shrink_lam_full)

        k_f = min(self.cfg.pca_k, xf_cl2n.shape[1] // 2)
        self.cl2n_pca_mu0, self.cl2n_pca_basis = _fit_pca_basis(xf_cl2n, k_f)
        zf = (xf_cl2n - self.cl2n_pca_mu0[None, :]) @ self.cl2n_pca_basis
        self.cl2n_pca_means = np.stack([zf[y == c].mean(axis=0) for c in range(k_cls)], axis=0)
        self.cl2n_pca_prec = _fixed_shrink_precision(zf - self.cl2n_pca_means[y], self.cfg.shrink_lam_pca)

        k_c = min(self.cfg.pca_k, xc_cl2n.shape[1] // 2)
        self.ctr_pca_mu0, self.ctr_pca_basis = _fit_pca_basis(xc_cl2n, k_c)
        zc = (xc_cl2n - self.ctr_pca_mu0[None, :]) @ self.ctr_pca_basis
        self.ctr_pca_means = np.stack([zc[y == c].mean(axis=0) for c in range(k_cls)], axis=0)
        self.ctr_pca_prec = _fixed_shrink_precision(zc - self.ctr_pca_means[y], self.cfg.shrink_lam_pca)
        return self

    def score(self, emb_final: np.ndarray, emb_ctr: np.ndarray) -> dict[str, np.ndarray]:
        xf = np.asarray(emb_final, dtype=np.float64)
        xc = np.asarray(emb_ctr, dtype=np.float64)
        xf_cl2n = _l2_normalize(xf - self.mu_global_f[None, :])
        xf_l2 = _l2_normalize(xf)
        xc_cl2n = _l2_normalize(xc - self.mu_global_c[None, :])

        cl2n_sh010 = _maha_min(xf_cl2n, self.cl2n_means, self.cl2n_prec)
        l2_sh010 = _maha_min(xf_l2, self.l2_means, self.l2_prec)

        df_c = xf_cl2n - self.cl2n_pca_mu0[None, :]
        zf = df_c @ self.cl2n_pca_basis
        cl2n_pca192 = _maha_min(zf, self.cl2n_pca_means, self.cl2n_pca_prec)
        vim_cl2n_k192 = np.linalg.norm(df_c - (zf @ self.cl2n_pca_basis.T), axis=-1)

        zc = (xc_cl2n - self.ctr_pca_mu0[None, :]) @ self.ctr_pca_basis
        ctr_cl2n_pca192 = _maha_min(zc, self.ctr_pca_means, self.ctr_pca_prec)
        return {
            "cl2n_sh010": cl2n_sh010,
            "l2_sh010": l2_sh010,
            "cl2n_pca192": cl2n_pca192,
            "ctr_cl2n_pca192": ctr_cl2n_pca192,
            "vim_cl2n_k192": vim_cl2n_k192,
        }


class AstroOODDetector:
    def __init__(self, num_classes: int = 5) -> None:
        self.num_classes = int(num_classes)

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
        xa = self.scaler.transform(astro).astype(np.float64)
        yhat = np.asarray(pred_cls, dtype=np.int64)
        astro_maha = _maha_min(xa, self.means, self.shared_prec)
        pcc_sq = np.empty(len(xa), dtype=np.float64)
        for c in range(self.num_classes):
            mask = yhat == c
            if np.any(mask):
                diff = xa[mask] - self.means[c]
                pcc_sq[mask] = np.sum((diff @ self.pcc_precs[c]) * diff, axis=1)
        return {"astro_maha": astro_maha, "astro_maha_pcc_pred": np.sqrt(np.maximum(pcc_sq, 0.0))}


def estimate_implied_u_k_from_tail(
    val_scores: np.ndarray,
    test_scores: np.ndarray,
    id_quantile: float,
    ood_prior: float,
    closed_acc: float = 0.98,
    use_smoothed_tau: bool = True,
) -> dict[str, float]:
    tau = smoothed_val_quantile(val_scores, id_quantile) if use_smoothed_tau else float(np.quantile(val_scores, id_quantile))
    fpr = float(np.mean(val_scores > tau))
    r_test = float(np.mean(test_scores > tau))
    pi = float(ood_prior)
    tp_u = max(r_test - (1.0 - pi) * fpr, 0.0)
    fp_u = (1.0 - pi) * fpr
    fn_u = max(pi - tp_u, 0.0)
    u_f1 = 2.0 * tp_u / max(2.0 * tp_u + fp_u + fn_u, 1e-12)
    tp_k = (1.0 - pi) * (1.0 - fpr) * closed_acc
    fp_k = (1.0 - pi) * (1.0 - fpr) * (1.0 - closed_acc) + fn_u
    fn_k = (1.0 - pi) * (1.0 - fpr) * (1.0 - closed_acc) + fp_u
    k_f1 = 2.0 * tp_k / max(2.0 * tp_k + fp_k + fn_k, 1e-12)
    return {"tau": tau, "fpr": fpr, "test_unk_rate": r_test, "U": u_f1, "K": k_f1, "score": u_f1 * k_f1}


def fuse_calibrated(cal_dict: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    b_norm5 = np.mean([cal_dict[s] for s in NORM5_SIGNALS], axis=0)
    b_astro = 0.5 * cal_dict["astro_maha"] + 0.5 * cal_dict["astro_maha_pcc_pred"]
    b_lo = cal_dict["base_log_odds"]
    return {
        "B_norm5": b_norm5,
        "B_astro": b_astro,
        "F_logodds_only": b_lo.copy(),
        "F_70_30": 0.70 * b_lo + 0.25 * b_norm5 + 0.05 * b_astro,
        "F_50_50": 0.50 * b_lo + 0.45 * b_norm5 + 0.05 * b_astro,
        "F_norm5_only": 0.95 * b_norm5 + 0.05 * b_astro,
    }


def fit_and_save_gal10_bank(
    bank_path: Path,
    run_name: str,
    model_filename: str,
    img_size: int,
    center_crop: bool,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    tr_ext: dict[str, np.ndarray],
    va_ext: dict[str, np.ndarray],
    train_labels: np.ndarray,
    val_labels: np.ndarray,
    train_astro: np.ndarray,
    val_astro: np.ndarray,
    cfg: OODConfig = OODConfig(),
) -> dict[str, Any]:
    """Fit exempt Plan B train_bank.safetensors strictly on train + val (ZERO test peeking)."""
    y_tr = np.asarray(train_labels, dtype=np.int64)
    y_va = np.asarray(val_labels, dtype=np.int64)

    map_5, M_5x10 = discover_active_channels_from_train(tr_ext["logits_10"], y_tr)
    T_10 = fit_temperature(va_ext["logits_10"][:, map_5], y_va)
    T_5 = fit_temperature(va_ext["logits_5"], y_va)

    acc_map5 = float(np.mean(va_ext["logits_10"][:, map_5].argmax(-1) == y_va))
    acc_head5 = float(np.mean(va_ext["logits_5"].argmax(-1) == y_va))
    use_head_5 = acc_head5 >= acc_map5
    val_preds = (va_ext["logits_5"] if use_head_5 else va_ext["logits_10"][:, map_5]).argmax(-1)

    det = Norm5BackboneDetector(num_classes=len(KNOWN_CLASSES), cfg=cfg).fit(
        tr_ext["emb_final"], tr_ext["emb_ctr"], y_tr
    )
    astro_scaler = AstroFeatureScaler.fit(train_astro)
    astro_det = AstroOODDetector(num_classes=len(KNOWN_CLASSES)).fit(train_astro, y_tr, scaler=astro_scaler)

    va_raw: dict[str, np.ndarray] = {}
    va_raw.update(compute_base_ood_signals(va_ext["logits_10"], map_5, T_10))
    va_raw.update(det.score(va_ext["emb_final"], va_ext["emb_ctr"]))
    va_raw.update(astro_det.score(val_astro, val_preds))

    calibrators: dict[str, RankProbitCalibrator] = {}
    va_cal: dict[str, np.ndarray] = {}
    for s_name, arr in va_raw.items():
        cal = RankProbitCalibrator.fit(arr)
        calibrators[s_name] = cal
        va_cal[s_name] = cal.transform(arr)

    fusions = fuse_calibrated(va_cal)
    taus = {fn: smoothed_val_quantile(fusions[fn], cfg.default_id_quantile) for fn in FUSION_NAMES}

    tensors: dict[str, np.ndarray] = {
        "train_emb_final": np.asarray(tr_ext["emb_final"], dtype=np.float32),
        "train_emb_ctr": np.asarray(tr_ext["emb_ctr"], dtype=np.float32),
        "train_labels": y_tr.astype(np.int64),
        "train_astro": np.asarray(train_astro, dtype=np.float32),
        "map_5": map_5.astype(np.int64),
        "M_5x10": M_5x10.astype(np.float32),
        "meta_scalars": np.array(
            [T_10, T_5, 1.0 if use_head_5 else 0.0, float(cfg.pca_k), cfg.shrink_lam_full, cfg.shrink_lam_pca, cfg.default_id_quantile],
            dtype=np.float32,
        ),
        "norm_mean": np.asarray(mean, dtype=np.float32),
        "norm_std": np.asarray(std, dtype=np.float32),
    }
    for fn in FUSION_NAMES:
        tensors[f"tau__{fn}"] = np.array([taus[fn]], dtype=np.float32)
    for k, v in astro_scaler.to_tensors().items():
        tensors[f"astro_scaler__{k}"] = v
    for s_name, cal in calibrators.items():
        tensors[f"cal__{s_name}__gx"] = cal.grid_x
        tensors[f"cal__{s_name}__gz"] = cal.grid_z
        tensors[f"cal__{s_name}__meta"] = cal.to_meta_vec()

    bank_path.parent.mkdir(parents=True, exist_ok=True)
    save_safetensors_np(
        tensors,
        str(bank_path),
        metadata={
            "run_name": run_name,
            "model_filename": model_filename,
            "img_size": str(img_size),
            "center_crop": "1" if center_crop else "0",
            "default_fusion": cfg.default_fusion,
        },
    )
    return {
        "map_5": map_5.tolist(),
        "M_5x10": M_5x10,
        "T_10": T_10,
        "T_5": T_5,
        "acc_map5": acc_map5,
        "acc_head5": acc_head5,
        "use_head_5": use_head_5,
        "taus": taus,
    }


class Gal10OODEngine:
    """Strictly per-sample inductive inference engine rebuilt solely from exempt train_bank.safetensors."""

    def __init__(self, bank_path: Path) -> None:
        self.bank_path = Path(bank_path)
        with safe_open(str(self.bank_path), framework="numpy") as f:
            meta = f.metadata() or {}
        raw = load_safetensors_np(str(self.bank_path))

        self.run_name = meta.get("run_name", "gal10_femto")
        self.model_filename = meta["model_filename"]
        self.img_size = int(meta["img_size"])
        self.center_crop = meta.get("center_crop", "1") == "1"
        self.default_fusion = meta.get("default_fusion", "F_50_50")
        self.mean = tuple(float(v) for v in raw["norm_mean"].tolist())
        self.std = tuple(float(v) for v in raw["norm_std"].tolist())

        ms = raw["meta_scalars"].astype(np.float64)
        self.T_10 = float(ms[0])
        self.T_5 = float(ms[1])
        self.use_head_5 = bool(ms[2] >= 0.5)
        self.cfg = OODConfig(
            pca_k=int(round(ms[3])),
            shrink_lam_full=float(ms[4]),
            shrink_lam_pca=float(ms[5]),
            default_id_quantile=float(ms[6]),
        )
        self.map_5 = raw["map_5"].astype(np.int64)
        self.M_5x10 = raw["M_5x10"].astype(np.float64)
        self.taus = {fn: float(raw[f"tau__{fn}"][0]) for fn in FUSION_NAMES}

        y_tr = raw["train_labels"].astype(np.int64)
        self.det = Norm5BackboneDetector(num_classes=len(KNOWN_CLASSES), cfg=self.cfg).fit(
            raw["train_emb_final"], raw["train_emb_ctr"], y_tr
        )
        scaler_dict = {k[len("astro_scaler__"):]: v for k, v in raw.items() if k.startswith("astro_scaler__")}
        astro_scaler = AstroFeatureScaler.from_tensors(scaler_dict)
        self.astro_det = AstroOODDetector(num_classes=len(KNOWN_CLASSES)).fit(
            raw["train_astro"], y_tr, scaler=astro_scaler
        )

        self.calibrators: dict[str, RankProbitCalibrator] = {}
        for s_name in BASE_SIGNALS + NORM5_SIGNALS + ASTRO_SIGNALS:
            self.calibrators[s_name] = RankProbitCalibrator.from_tensors(
                raw[f"cal__{s_name}__gx"], raw[f"cal__{s_name}__gz"], raw[f"cal__{s_name}__meta"]
            )

    def score_batch(
        self,
        ext: dict[str, np.ndarray],
        astro: np.ndarray,
        fusion_name: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Strictly per-sample scoring returning (pred_cls, active_score, cal_signals, fusions)."""
        logits_cls = ext["logits_5"] if self.use_head_5 else ext["logits_10"][:, self.map_5]
        pred_cls = logits_cls.argmax(axis=-1).astype(np.int64)

        raw_s: dict[str, np.ndarray] = {}
        raw_s.update(compute_base_ood_signals(ext["logits_10"], self.map_5, self.T_10))
        raw_s.update(self.det.score(ext["emb_final"], ext["emb_ctr"]))
        raw_s.update(self.astro_det.score(astro, pred_cls))

        cal_s = {k: self.calibrators[k].transform(v) for k, v in raw_s.items()}
        fusions = fuse_calibrated(cal_s)
        fn = fusion_name if fusion_name is not None else self.default_fusion
        return pred_cls, fusions[fn], cal_s, fusions


def run_ood_sign_assertions() -> None:
    rng = np.random.default_rng(7)
    n_tr, d = 500, 64
    y = rng.integers(0, 5, size=n_tr)
    centers = rng.normal(0.0, 4.0, size=(5, d))
    x_tr = centers[y] + rng.normal(0.0, 0.3, size=(n_tr, d))
    x_id = centers[rng.integers(0, 5, size=100)] + rng.normal(0.0, 0.3, size=(100, d))
    x_ood = rng.normal(0.0, 5.0, size=(100, d))

    det = Norm5BackboneDetector(num_classes=5, cfg=OODConfig(pca_k=32)).fit(x_tr, x_tr, y)
    si, so = det.score(x_id, x_id), det.score(x_ood, x_ood)
    for k in NORM5_SIGNALS:
        assert float(np.median(so[k])) > float(np.median(si[k])), f"Sign failure on {k}"

    # Verify base_log_odds sign: known channel high -> low OOD score; unknown channel high -> high OOD score
    map_5 = np.array([4, 2, 3, 5, 7], dtype=np.int64)
    lg_id = np.zeros((10, 10)); lg_id[:, 2] = 5.0
    lg_ood = np.zeros((10, 10)); lg_ood[:, 0] = 5.0
    assert float(compute_base_ood_signals(lg_ood, map_5, 1.0)["base_log_odds"].mean()) > float(
        compute_base_ood_signals(lg_id, map_5, 1.0)["base_log_odds"].mean()
    )
