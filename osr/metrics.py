"""Exact U × K competition metric, outlier-proof global calibrators, and LOCO fusion optimizer (v3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.stats import norm
from sklearn.metrics import f1_score, roc_auc_score


def compute_u_k_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_known_classes: int,
) -> dict[str, float]:
    """Exact Kaggle competition metric Score = U * K.

    - U: F1 of the `unknown` class (label = num_known_classes)
    - K: Macro F1 over the known classes (labels = 0..num_known_classes-1)
    """
    unk_idx = int(num_known_classes)
    u_f1 = float(f1_score(y_true == unk_idx, y_pred == unk_idx, zero_division=0))
    known_labels = list(range(num_known_classes))
    k_f1 = float(f1_score(y_true, y_pred, labels=known_labels, average="macro", zero_division=0))
    return {"U": u_f1, "K": k_f1, "score": u_f1 * k_f1}


def compute_weighted_u_k_at_prior(
    id_scores: np.ndarray,
    ood_scores: np.ndarray,
    id_preds: np.ndarray,
    id_labels: np.ndarray,
    ood_preds: np.ndarray,
    threshold: float,
    num_known_classes: int,
    ood_prior: float = 0.30,
) -> dict[str, float]:
    """Deterministic analytical Score = U * K at an arbitrary OOD prevalence `ood_prior`."""
    n_id = len(id_scores)
    n_ood = len(ood_scores)
    if n_id == 0 or n_ood == 0:
        return {"U": 0.0, "K": 0.0, "score": 0.0, "id_accept_rate": 0.0, "ood_recall": 0.0}

    w_id = (1.0 - float(ood_prior)) / float(n_id)
    w_ood = float(ood_prior) / float(n_ood)

    id_is_unk = id_scores > threshold
    ood_is_unk = ood_scores > threshold

    tp_u = w_ood * float(np.sum(ood_is_unk))
    fp_u = w_id * float(np.sum(id_is_unk))
    fn_u = w_ood * float(np.sum(~ood_is_unk))
    denom_u = 2.0 * tp_u + fp_u + fn_u
    u_f1 = (2.0 * tp_u / denom_u) if denom_u > 0.0 else 0.0

    id_pred_osr = np.where(id_is_unk, num_known_classes, id_preds)
    ood_pred_osr = np.where(ood_is_unk, num_known_classes, ood_preds)

    f1s = []
    for c in range(num_known_classes):
        tp = w_id * float(np.sum((id_labels == c) & (id_pred_osr == c)))
        fn = w_id * float(np.sum((id_labels == c) & (id_pred_osr != c)))
        fp_from_id = w_id * float(np.sum((id_labels != c) & (id_pred_osr == c)))
        fp_from_ood = w_ood * float(np.sum(ood_pred_osr == c))
        denom = 2.0 * tp + fp_from_id + fp_from_ood + fn
        f1s.append((2.0 * tp / denom) if denom > 0.0 else 0.0)
    k_f1 = float(np.mean(f1s))

    return {
        "U": float(u_f1),
        "K": float(k_f1),
        "score": float(u_f1 * k_f1),
        "id_accept_rate": float(np.mean(~id_is_unk)),
        "ood_recall": float(np.mean(ood_is_unk)),
        "pred_unk_rate": float((1.0 - ood_prior) * np.mean(id_is_unk) + ood_prior * np.mean(ood_is_unk)),
    }


def estimate_implied_u_k_from_tail(
    val_scores: np.ndarray,
    test_scores: np.ndarray,
    id_quantile: float,
    ood_prior: float,
    closed_acc: float = 0.983,
) -> dict[str, float]:
    """Inductive analytical estimate of (U, K, U*K) from val vs test tail excess at prior `ood_prior`."""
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
    return {
        "q": float(id_quantile),
        "pred_unk": pred_unk,
        "tpr_ood": tpr_ood,
        "U": float(u_f1),
        "K": float(k_f1),
        "score": float(u_f1 * k_f1),
    }


# ---------------------------------------------------------------------------
# Strictly Inductive Calibrators (fit ONLY on ID validation / OOF scores!)
# ---------------------------------------------------------------------------

class GlobalRankProbitCalibrator:
    """Method A (Default): Global Rank-Probit with smooth linear upper/lower tail extrapolation.

    - Inside [q01, q99]: smooth empirical CDF -> standard normal Phi^{-1}(p).
    - Above q99: linear extrapolation using the local upper slope between q95 and q99,
      so extreme OODs retain exact ordering without clipping or +38 outlier domination.
    - Below q01: linear extrapolation using the local lower slope between q01 and q05.
    """

    def __init__(self, p_lo: float = 0.01, p_hi: float = 0.99) -> None:
        self.p_lo = float(p_lo)
        self.p_hi = float(p_hi)
        self._grid_x: np.ndarray | None = None
        self._grid_z: np.ndarray | None = None
        self._q_lo: float = 0.0
        self._q_hi: float = 1.0
        self._z_lo: float = float(norm.ppf(self.p_lo))
        self._z_hi: float = float(norm.ppf(self.p_hi))
        self._slope_lo: float = 1.0
        self._slope_hi: float = 1.0

    def fit(self, val_scores: np.ndarray, val_preds: np.ndarray | None = None) -> "GlobalRankProbitCalibrator":
        s = np.asarray(val_scores, dtype=np.float64)
        # Use 201 quantile knots spanning [p_lo, p_hi] for fast, smooth monotonic interpolation
        probs = np.linspace(self.p_lo, self.p_hi, 201)
        qx = np.quantile(s, probs)
        # Enforce strictly non-decreasing unique knot interpolation cleanly
        q01 = float(np.quantile(s, self.p_lo))
        q05 = float(np.quantile(s, 0.05))
        q95 = float(np.quantile(s, 0.95))
        q99 = float(np.quantile(s, self.p_hi))
        iqr_scale = max(float(np.quantile(s, 0.75) - np.quantile(s, 0.25)) / 1.3489795, float(np.std(s)) * 0.25, 1e-6)

        self._grid_x = qx
        self._grid_z = norm.ppf(probs)
        self._q_lo = q01
        self._q_hi = q99
        self._z_lo = float(norm.ppf(self.p_lo))
        self._z_hi = float(norm.ppf(self.p_hi))

        z05 = float(norm.ppf(0.05))
        z95 = float(norm.ppf(0.95))
        dx_hi = max(q99 - q95, iqr_scale * 0.25, 1e-6)
        dx_lo = max(q05 - q01, iqr_scale * 0.25, 1e-6)
        self._slope_hi = (self._z_hi - z95) / dx_hi
        self._slope_lo = (z05 - self._z_lo) / dx_lo
        return self

    def transform(self, scores: np.ndarray, preds: np.ndarray | None = None) -> np.ndarray:
        assert self._grid_x is not None and self._grid_z is not None
        s = np.asarray(scores, dtype=np.float64)
        out = np.interp(s, self._grid_x, self._grid_z)
        hi_mask = s > self._q_hi
        if np.any(hi_mask):
            out[hi_mask] = self._z_hi + self._slope_hi * (s[hi_mask] - self._q_hi)
        lo_mask = s < self._q_lo
        if np.any(lo_mask):
            out[lo_mask] = self._z_lo + self._slope_lo * (s[lo_mask] - self._q_lo)
        return out


class LogRobustCalibrator:
    """Method B: Log-compressed global robust (median/IQR) standardization."""

    def __init__(self) -> None:
        self.q05: float = 0.0
        self.scale0: float = 1.0
        self.med: float = 0.0
        self.iqr_std: float = 1.0

    def _compress(self, s: np.ndarray) -> np.ndarray:
        d = (s - self.q05) / self.scale0
        return np.where(d >= 0.0, np.log1p(np.maximum(d, 0.0)), d)

    def fit(self, val_scores: np.ndarray, val_preds: np.ndarray | None = None) -> "LogRobustCalibrator":
        s = np.asarray(val_scores, dtype=np.float64)
        self.q05 = float(np.quantile(s, 0.05))
        iqr = float(np.quantile(s, 0.75) - np.quantile(s, 0.25))
        self.scale0 = max(iqr / 1.3489795, float(np.std(s)) * 0.25, 1e-6)
        t = self._compress(s)
        self.med = float(np.median(t))
        t_iqr = float(np.quantile(t, 0.75) - np.quantile(t, 0.25))
        self.iqr_std = max(t_iqr / 1.3489795, float(np.std(t)) * 0.25, 1e-6)
        return self

    def transform(self, scores: np.ndarray, preds: np.ndarray | None = None) -> np.ndarray:
        t = self._compress(np.asarray(scores, dtype=np.float64))
        return (t - self.med) / self.iqr_std


class GlobalRobustCalibrator:
    """Global median/IQR standardization (no log transform, no per-class splitting)."""

    def __init__(self) -> None:
        self.med: float = 0.0
        self.iqr_std: float = 1.0

    def fit(self, val_scores: np.ndarray, val_preds: np.ndarray | None = None) -> "GlobalRobustCalibrator":
        s = np.asarray(val_scores, dtype=np.float64)
        self.med = float(np.median(s))
        iqr = float(np.quantile(s, 0.75) - np.quantile(s, 0.25))
        self.iqr_std = max(iqr / 1.3489795, float(np.std(s)) * 0.25, 1e-6)
        return self

    def transform(self, scores: np.ndarray, preds: np.ndarray | None = None) -> np.ndarray:
        return (np.asarray(scores, dtype=np.float64) - self.med) / self.iqr_std


@dataclass
class PerClassCalibrator:
    """Optional per-predicted-class standardization (kept for LOCO ablation vs global)."""

    num_classes: int
    robust: bool = True
    locs: np.ndarray | None = None
    scales: np.ndarray | None = None
    global_loc: float = 0.0
    global_scale: float = 1.0

    def fit(self, val_scores: np.ndarray, val_preds: np.ndarray) -> "PerClassCalibrator":
        s = np.asarray(val_scores, dtype=np.float64)
        p = np.asarray(val_preds, dtype=np.int64)

        if self.robust:
            g_loc = float(np.median(s))
            g_iqr = float(np.quantile(s, 0.75) - np.quantile(s, 0.25))
            g_scale = max(g_iqr / 1.3489795, float(np.std(s)) * 0.5, 1e-6)
        else:
            g_loc = float(np.mean(s))
            g_scale = max(float(np.std(s)), 1e-6)

        self.global_loc = g_loc
        self.global_scale = g_scale
        locs = np.full(self.num_classes, g_loc, dtype=np.float64)
        scales = np.full(self.num_classes, g_scale, dtype=np.float64)

        for c in range(self.num_classes):
            sub = s[p == c]
            if len(sub) >= 10:
                if self.robust:
                    loc = float(np.median(sub))
                    iqr = float(np.quantile(sub, 0.75) - np.quantile(sub, 0.25))
                    scale = max(iqr / 1.3489795, float(np.std(sub)) * 0.5, g_scale * 0.25, 1e-6)
                else:
                    loc = float(np.mean(sub))
                    scale = max(float(np.std(sub)), g_scale * 0.25, 1e-6)
                locs[c] = loc
                scales[c] = scale

        self.locs = locs
        self.scales = scales
        return self

    def transform(self, scores: np.ndarray, preds: np.ndarray) -> np.ndarray:
        assert self.locs is not None and self.scales is not None
        s = np.asarray(scores, dtype=np.float64)
        p = np.asarray(preds, dtype=np.int64)
        return (s - self.locs[p]) / self.scales[p]


def make_calibrator(mode: str = "rank_probit_tail", num_classes: int = 5):
    m = mode.strip().lower()
    if m == "rank_probit_tail":
        return GlobalRankProbitCalibrator()
    if m == "log_robust":
        return LogRobustCalibrator()
    if m == "global_robust":
        return GlobalRobustCalibrator()
    if m == "per_class":
        return PerClassCalibrator(num_classes=num_classes, robust=True)
    raise ValueError(f"Unknown calibration mode: {mode}")


def evaluate_loco_fold(
    id_scores: np.ndarray,
    ood_scores: np.ndarray,
    id_preds: np.ndarray,
    id_labels: np.ndarray,
    ood_preds: np.ndarray,
    num_known_classes: int,
    priors: Sequence[float] = (0.22, 0.28, 0.33, 0.38),
    cal_mode: str = "rank_probit_tail",
) -> dict[str, float]:
    """Evaluate one LOCO fold with AUROC, FPR@95TPR, and exact multi-prior weighted U × K."""
    if cal_mode and cal_mode != "none":
        cal = make_calibrator(cal_mode, num_classes=num_known_classes).fit(id_scores, id_preds)
        s_id = cal.transform(id_scores, id_preds)
        s_ood = cal.transform(ood_scores, ood_preds)
    else:
        s_id = np.asarray(id_scores, dtype=np.float64)
        s_ood = np.asarray(ood_scores, dtype=np.float64)

    y_bin = np.concatenate([np.zeros(len(s_id), dtype=np.int32), np.ones(len(s_ood), dtype=np.int32)])
    s_all = np.concatenate([s_id, s_ood])
    auroc = float(roc_auc_score(y_bin, s_all))
    tau_95 = float(np.quantile(s_id, 0.95))
    fpr95 = float(np.mean(s_ood <= tau_95))

    closed_acc = float(np.mean(id_preds == id_labels))
    closed_f1 = float(
        f1_score(id_labels, id_preds, labels=list(range(num_known_classes)), average="macro", zero_division=0)
    )

    q_grid = np.linspace(0.75, 0.98, 47)
    best_q = 0.90
    best_mean_score = -1.0
    best_by_prior: dict[float, dict[str, float]] = {}

    for q in q_grid:
        tau = float(np.quantile(s_id, q))
        res_p = {
            p: compute_weighted_u_k_at_prior(
                s_id, s_ood, id_preds, id_labels, ood_preds, tau, num_known_classes, ood_prior=p
            )
            for p in priors
        }
        mean_sc = float(np.mean([r["score"] for r in res_p.values()]))
        if mean_sc > best_mean_score:
            best_mean_score = mean_sc
            best_q = float(q)
            best_by_prior = res_p

    ref_p = min(priors, key=lambda x: abs(x - 0.30))
    m_q90 = compute_weighted_u_k_at_prior(
        s_id, s_ood, id_preds, id_labels, ood_preds, float(np.quantile(s_id, 0.90)), num_known_classes, ood_prior=ref_p
    )

    out = {
        "closed_acc": closed_acc,
        "closed_f1": closed_f1,
        "auroc": auroc,
        "fpr95": fpr95,
        "best_id_quantile": best_q,
        "best_multi_prior_score": best_mean_score,
        "score_ref_opt": best_by_prior[ref_p]["score"],
        "U_ref_opt": best_by_prior[ref_p]["U"],
        "K_ref_opt": best_by_prior[ref_p]["K"],
        "score_ref_q90": m_q90["score"],
    }
    for p in priors:
        tag = f"p{int(round(p * 100))}"
        out[f"score_{tag}_opt"] = best_by_prior[p]["score"]
    return out


def optimize_fusion_weights_on_loco(
    fold_signals: list[dict[str, tuple[np.ndarray, np.ndarray]]],
    fold_meta: list[dict[str, np.ndarray]],
    signal_keys: list[str],
    num_known_classes: int = 4,
    priors: Sequence[float] = (0.22, 0.28, 0.33, 0.38),
    cal_mode: str = "rank_probit_tail",
    l2_reg: float = 0.015,
) -> tuple[dict[str, float], float, dict[str, float]]:
    """Optimize simplex fusion weights w >= 0, sum(w) = 1 and ID quantile q* across LOCO folds.

    Includes mild L2 regularization toward uniform weights (`l2_reg * ||w - 1/M||^2`) to
    prevent overfitting to 5 held-out classes.
    """
    n_sig = len(signal_keys)
    u_vec = np.ones(n_sig, dtype=np.float64) / float(n_sig)

    std_folds: list[tuple[np.ndarray, np.ndarray]] = []
    for f_idx, sig_dict in enumerate(fold_signals):
        id_preds = fold_meta[f_idx]["id_preds"]
        ood_preds = fold_meta[f_idx]["ood_preds"]
        id_cols, ood_cols = [], []
        for k in signal_keys:
            s_id, s_ood = sig_dict[k]
            cal = make_calibrator(cal_mode, num_classes=num_known_classes).fit(s_id, id_preds)
            id_cols.append(cal.transform(s_id, id_preds))
            ood_cols.append(cal.transform(s_ood, ood_preds))
        std_folds.append((np.stack(id_cols, axis=1), np.stack(ood_cols, axis=1)))

    q_grid = np.linspace(0.80, 0.96, 17)

    def _eval_weights(w: np.ndarray) -> tuple[float, float, float, float]:
        w = np.maximum(w, 0.0)
        if w.sum() <= 0:
            return -1e9, 0.0, 0.90, 0.5
        w = w / w.sum()
        scores_by_q = np.zeros(len(q_grid), dtype=np.float64)
        aurocs = []
        for f_idx, (x_id, x_ood) in enumerate(std_folds):
            s_id = x_id @ w
            s_ood = x_ood @ w
            y_bin = np.concatenate([np.zeros(len(s_id)), np.ones(len(s_ood))])
            aurocs.append(float(roc_auc_score(y_bin, np.concatenate([s_id, s_ood]))))
            id_preds = fold_meta[f_idx]["id_preds"]
            id_labels = fold_meta[f_idx]["id_labels"]
            ood_preds = fold_meta[f_idx]["ood_preds"]
            for qi, q in enumerate(q_grid):
                tau = float(np.quantile(s_id, q))
                sc = np.mean([
                    compute_weighted_u_k_at_prior(
                        s_id, s_ood, id_preds, id_labels, ood_preds, tau, num_known_classes, ood_prior=p
                    )["score"]
                    for p in priors
                ])
                scores_by_q[qi] += sc / len(std_folds)
        best_qi = int(np.argmax(scores_by_q))
        raw_sc = float(scores_by_q[best_qi])
        reg_obj = raw_sc - float(l2_reg) * float(np.sum((w - u_vec) ** 2))
        return reg_obj, raw_sc, float(q_grid[best_qi]), float(np.mean(aurocs))

    rng = np.random.default_rng(42)
    candidates = [u_vec.copy()]
    for i in range(n_sig):
        e = np.zeros(n_sig)
        e[i] = 1.0
        candidates.append(e)
    for alpha in (0.5, 1.5, 3.0):
        candidates.extend(rng.dirichlet(np.full(n_sig, alpha), size=100))

    best_w = candidates[0]
    best_obj, best_sc, best_q, best_auc = _eval_weights(best_w)
    for w in candidates[1:]:
        obj, sc, q, auc = _eval_weights(w)
        if obj > best_obj + 1e-6 or (abs(obj - best_obj) <= 1e-6 and auc > best_auc):
            best_obj, best_sc, best_q, best_auc, best_w = obj, sc, q, auc, w

    for step in (0.10, 0.04, 0.015):
        improved = True
        while improved:
            improved = False
            for i in range(n_sig):
                for delta in (step, -step):
                    cand = best_w.copy()
                    cand[i] = max(0.0, cand[i] + delta)
                    if cand.sum() <= 0:
                        continue
                    cand /= cand.sum()
                    obj, sc, q, auc = _eval_weights(cand)
                    if obj > best_obj + 1e-5:
                        best_obj, best_sc, best_q, best_auc, best_w = obj, sc, q, auc, cand
                        improved = True

    # Fine quantile sweep at winning weights
    q_fine = np.linspace(0.78, 0.97, 39)
    fine_scores = np.zeros(len(q_fine), dtype=np.float64)
    for f_idx, (x_id, x_ood) in enumerate(std_folds):
        s_id = x_id @ best_w
        s_ood = x_ood @ best_w
        id_preds = fold_meta[f_idx]["id_preds"]
        id_labels = fold_meta[f_idx]["id_labels"]
        ood_preds = fold_meta[f_idx]["ood_preds"]
        for qi, q in enumerate(q_fine):
            tau = float(np.quantile(s_id, q))
            sc = np.mean([
                compute_weighted_u_k_at_prior(
                    s_id, s_ood, id_preds, id_labels, ood_preds, tau, num_known_classes, ood_prior=p
                )["score"]
                for p in priors
            ])
            fine_scores[qi] += sc / len(std_folds)
    best_qi = int(np.argmax(fine_scores))
    best_q = float(q_fine[best_qi])
    best_sc = float(fine_scores[best_qi])

    weights_dict = {k: float(best_w[i]) for i, k in enumerate(signal_keys)}
    summary = {
        "best_multi_prior_score": best_sc,
        "best_id_quantile": best_q,
        "mean_auroc": best_auc,
        "cal_mode": cal_mode,
        "l2_reg": float(l2_reg),
    }
    return weights_dict, best_q, summary
