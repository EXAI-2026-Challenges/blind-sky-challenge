"""Vectorized pure-geometry multi-layer & multi-signal OOD scoring engine (v3).

STRICT SIGN CONVENTION THROUGHOUT THIS MODULE:
    HIGHER score  =>  MORE LIKELY `unknown` (out-of-distribution).
    LOWER  score  =>  MORE LIKELY known (in-distribution).

Every scorer is strictly inductive (per-sample at test time; fit exclusively on train/val).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize_scalar

# Pure geometric signals on emb_final (available for both fine-tuned and frozen models)
GEOM_FINAL_SIGNALS: tuple[str, ...] = ("maha", "maha_l2", "maha_pcc", "vim_resid", "knn", "knn_multi")
# Signals on emb_mid (available when intermediate features are extracted)
GEOM_MID_SIGNALS: tuple[str, ...] = ("mid_maha", "mid_knn")
# Fine-tuned head-dependent geometric signal
HEAD_GEOM_SIGNALS: tuple[str, ...] = ("fdbd",)
# Buffer-only (no k-NN reference bank needed) signals for compliance benchmarking
BUFFER_ONLY_SIGNALS: tuple[str, ...] = ("maha", "maha_l2", "maha_pcc", "vim_resid", "mid_maha", "fdbd")
# Canonical ordered list of all per-backbone signals (note: RMDS intentionally removed!)
SIGNAL_NAMES: tuple[str, ...] = GEOM_FINAL_SIGNALS + GEOM_MID_SIGNALS + HEAD_GEOM_SIGNALS


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Fit scalar temperature T > 0 by minimizing NLL strictly on ID validation logits."""
    logits_t = torch.from_numpy(np.asarray(val_logits, dtype=np.float64))
    labels_t = torch.from_numpy(np.asarray(val_labels, dtype=np.int64))

    def _nll(log_t: float) -> float:
        t = float(np.exp(log_t))
        return float(F.cross_entropy(logits_t / t, labels_t).item())

    res = minimize_scalar(_nll, bounds=(np.log(0.1), np.log(10.0)), method="bounded")
    return float(np.exp(res.x))


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / float(temperature)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def cross_model_disagreement(probs_list: Sequence[np.ndarray]) -> np.ndarray:
    """Jensen-Shannon divergence across M >= 2 models' calibrated class probabilities.

    Strictly per-sample. Higher = greater inter-model disagreement = more likely OOD.
    """
    if len(probs_list) < 2:
        n = len(probs_list[0]) if probs_list else 0
        return np.zeros(n, dtype=np.float64)
    stacked = np.stack([np.asarray(p, dtype=np.float64) for p in probs_list], axis=1)  # (N, M, K)
    eps = 1e-12
    mean_p = stacked.mean(axis=1)
    h_mean = -(mean_p * np.log(np.clip(mean_p, eps, 1.0))).sum(axis=-1)
    h_models = -(stacked * np.log(np.clip(stacked, eps, 1.0))).sum(axis=-1).mean(axis=1)
    return np.maximum(h_mean - h_models, 0.0).astype(np.float64)


def _l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, eps)


def fit_shrinkage_precision(centered: np.ndarray, method: str = "lw") -> tuple[np.ndarray, float]:
    """Fast exact Ledoit-Wolf or OAS shrinkage precision matrix (10-30x faster than sklearn for D>=768).

    `centered`: (N, D) float64 array already mean-centered.
    Returns `(precision_matrix, shrinkage_alpha)`.
    """
    x = np.asarray(centered, dtype=np.float64)
    n, d = x.shape
    emp_cov = (x.T @ x) / float(max(n, 1))
    mu = float(np.trace(emp_cov)) / float(d)
    tr_s2 = float(np.sum(emp_cov * emp_cov))  # ||S||_F^2

    if method == "oas":
        # Exact Chen et al. (2010) Oracle Approximating Shrinkage formula (O(D^2))
        tr_s = mu * d
        num = (1.0 - 2.0 / d) * tr_s2 + tr_s * tr_s
        den = (n + 1.0 - 2.0 / d) * (tr_s2 - (tr_s * tr_s) / d)
        shrink = 1.0 if den <= 1e-18 else float(np.clip(num / den, 0.0, 1.0))
    else:
        # Exact Ledoit-Wolf (2004) analytical shrinkage computed in fast vectorized BLAS
        # delta = ||S - mu I||_F^2 = tr(S^2) - d * mu^2
        delta = max(tr_s2 - d * mu * mu, 0.0)
        # beta_bar = (1/n^2) * sum_i ||x_i x_i^T - S||_F^2 = (1/n^2) * (sum_i ||x_i||^4 - n * ||S||_F^2)
        sq_norms = np.sum(x * x, axis=1)
        sum_norm4 = float(np.sum(sq_norms * sq_norms))
        beta = max((sum_norm4 / float(n) - tr_s2) / float(n), 0.0)
        shrink = 1.0 if delta <= 1e-18 else float(np.clip(beta / delta, 0.0, 1.0))

    shrunk = (1.0 - shrink) * emp_cov
    shrunk.flat[:: d + 1] += shrink * mu
    # Tiny numerical floor for guaranteed positive-definiteness
    eps_diag = max(mu * 1e-6, 1e-9)
    shrunk.flat[:: d + 1] += eps_diag
    # Fast symmetric positive-definite inverse via Cholesky/eigh
    eigvals, eigvecs = np.linalg.eigh(shrunk)
    eigvals = np.maximum(eigvals, eps_diag)
    prec = (eigvecs * (1.0 / eigvals)) @ eigvecs.T
    return prec, shrink


def _mahalanobis_min(x: np.ndarray, class_means: np.ndarray, shared_prec: np.ndarray) -> np.ndarray:
    n = len(x)
    num_classes = len(class_means)
    sq_dists = np.empty((n, num_classes), dtype=np.float64)
    for c in range(num_classes):
        diff = x - class_means[c]
        sq_dists[:, c] = np.sum((diff @ shared_prec) * diff, axis=1)
    return np.sqrt(np.maximum(sq_dists.min(axis=1), 0.0))


def _knn_distances_multi(
    query_emb: np.ndarray,
    ref_emb_norm: np.ndarray,
    ks: Sequence[int] = (10, 20, 50),
) -> dict[int, np.ndarray]:
    """Cosine distance (1 - cos_sim) to k-th nearest training neighbor for multiple k in one pass."""
    q = _l2_normalize(np.asarray(query_emb, dtype=np.float32))
    max_k = min(max(ks), len(ref_emb_norm))
    ks_eff = [min(k, len(ref_emb_norm)) for k in ks]

    use_gpu = torch.cuda.is_available() and len(q) >= 64
    if use_gpu:
        device = torch.device("cuda")
        ref_t = torch.from_numpy(ref_emb_norm).to(device)
        out = {k: np.empty(len(q), dtype=np.float64) for k in ks}
        bs = 1024
        with torch.inference_mode():
            for s in range(0, len(q), bs):
                qb = torch.from_numpy(q[s : s + bs]).to(device)
                sims = qb @ ref_t.T  # (B, N_tr)
                topk_vals = torch.topk(sims, k=max_k, dim=-1, largest=True, sorted=True).values
                for k, ke in zip(ks, ks_eff):
                    out[k][s : s + bs] = (1.0 - topk_vals[:, ke - 1]).float().cpu().numpy()
        return out

    sims = q @ ref_emb_norm.T
    n_ref = sims.shape[1]
    out = {}
    for k, ke in zip(ks, ks_eff):
        kth = np.partition(sims, n_ref - ke, axis=1)[:, n_ref - ke]
        out[k] = (1.0 - kth).astype(np.float64)
    return out


@dataclass
class BackboneOODDetector:
    """Strictly inductive pure-geometry OOD detector for fine-tuned OR frozen backbones."""

    num_classes: int
    knn_k: int = 20
    knn_multi_ks: tuple[int, ...] = (10, 20, 50)
    vim_var_ratio: float = 0.95

    # Fitted parameters (emb_final)
    temperature: float = 1.0
    class_means: np.ndarray | None = None
    shared_prec: np.ndarray | None = None
    class_means_l2: np.ndarray | None = None
    shared_prec_l2: np.ndarray | None = None
    per_class_precs: list[np.ndarray] | None = None
    vim_origin: np.ndarray | None = None
    vim_basis: np.ndarray | None = None
    train_emb_norm: np.ndarray | None = None
    train_mean: np.ndarray | None = None

    # Head parameters for fDBD (fine-tuned models only)
    head_weight: np.ndarray | None = None
    head_bias: np.ndarray | None = None
    pair_w_norms: np.ndarray | None = None  # (K, K) ||w_c - w_j||_2

    # Fitted parameters (emb_mid, optional)
    has_mid: bool = False
    mid_class_means: np.ndarray | None = None
    mid_shared_prec: np.ndarray | None = None
    mid_train_emb_norm: np.ndarray | None = None

    def fit(
        self,
        train_emb: np.ndarray,
        train_labels: np.ndarray,
        train_logits: np.ndarray | None = None,
        head_weight: np.ndarray | None = None,
        head_bias: np.ndarray | None = None,
        val_logits: np.ndarray | None = None,
        val_labels: np.ndarray | None = None,
        train_emb_mid: np.ndarray | None = None,
    ) -> "BackboneOODDetector":
        x_tr = np.asarray(train_emb, dtype=np.float64)
        y_tr = np.asarray(train_labels, dtype=np.int64)
        n_tr, dim = x_tr.shape

        # 1. Temperature scaling strictly on ID val logits (fine-tuned models only)
        if val_logits is not None and val_labels is not None:
            self.temperature = fit_temperature(val_logits, val_labels)
        elif train_logits is not None:
            self.temperature = fit_temperature(train_logits, y_tr)
        else:
            self.temperature = 1.0

        # 2. Shared Ledoit-Wolf Mahalanobis on raw emb_final
        means = np.stack([x_tr[y_tr == c].mean(axis=0) for c in range(self.num_classes)], axis=0)
        centered = x_tr - means[y_tr]
        self.class_means = means
        self.shared_prec, _ = fit_shrinkage_precision(centered, method="lw")
        self.train_mean = x_tr.mean(axis=0)

        # 3. Shared Ledoit-Wolf Mahalanobis on L2-normalized emb_final
        x_tr_l2 = _l2_normalize(x_tr)
        means_l2 = np.stack([x_tr_l2[y_tr == c].mean(axis=0) for c in range(self.num_classes)], axis=0)
        self.class_means_l2 = means_l2
        self.shared_prec_l2, _ = fit_shrinkage_precision(x_tr_l2 - means_l2[y_tr], method="lw")

        # 4. Per-Class OAS Shrinkage Mahalanobis (class-specific covariance)
        pcc_precs: list[np.ndarray] = []
        for c in range(self.num_classes):
            sub = x_tr[y_tr == c] - means[c]
            if len(sub) >= 16:
                prec_c, _ = fit_shrinkage_precision(sub, method="oas")
            else:
                prec_c = self.shared_prec
            pcc_precs.append(prec_c)
        self.per_class_precs = pcc_precs

        # 5. Pure ViM Orthogonal Residual Subspace (no softmax saturation)
        if head_weight is not None and head_bias is not None:
            w = np.asarray(head_weight, dtype=np.float64)
            b = np.asarray(head_bias, dtype=np.float64)
            u = -(np.linalg.pinv(w) @ b)
            self.head_weight = w
            self.head_bias = b
            # Precompute pairwise ||w_c - w_j||_2 for fDBD
            diff_w = w[:, None, :] - w[None, :, :]  # (K, K, D)
            self.pair_w_norms = np.maximum(np.linalg.norm(diff_w, axis=-1), 1e-8)
        else:
            u = self.train_mean.copy()
            self.head_weight = None
            self.head_bias = None
            self.pair_w_norms = None

        xc = x_tr - u[None, :]
        cov = (xc.T @ xc) / float(max(1, n_tr - 1))
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        eigvecs = eigvecs[:, order]

        cum_var = np.cumsum(eigvals) / max(float(eigvals.sum()), 1e-12)
        n_var = int(np.searchsorted(cum_var, self.vim_var_ratio) + 1)
        r = min(max(n_var, min(32, dim // 4)), dim // 2)
        self.vim_origin = u
        self.vim_basis = eigvecs[:, :r]

        # 6. Cosine k-NN normalized reference bank
        self.train_emb_norm = x_tr_l2.astype(np.float32)

        # 7. Intermediate layer (emb_mid) Mahalanobis + k-NN (optional)
        if train_emb_mid is not None:
            xm_tr = np.asarray(train_emb_mid, dtype=np.float64)
            m_means = np.stack([xm_tr[y_tr == c].mean(axis=0) for c in range(self.num_classes)], axis=0)
            self.mid_class_means = m_means
            # Use OAS for higher-dim mid embeddings (e.g. 1536/2048-d) for strong shrinkage stability
            self.mid_shared_prec, _ = fit_shrinkage_precision(xm_tr - m_means[y_tr], method="oas")
            self.mid_train_emb_norm = _l2_normalize(xm_tr).astype(np.float32)
            self.has_mid = True
        else:
            self.has_mid = False
            self.mid_class_means = None
            self.mid_shared_prec = None
            self.mid_train_emb_norm = None

        return self

    def score(
        self,
        emb: np.ndarray,
        logits: np.ndarray | None = None,
        emb_mid: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Compute all per-sample pure-geometry OOD signals. HIGHER = MORE LIKELY OOD."""
        assert self.class_means is not None and self.shared_prec is not None
        assert self.class_means_l2 is not None and self.shared_prec_l2 is not None
        assert self.per_class_precs is not None
        assert self.vim_origin is not None and self.vim_basis is not None
        assert self.train_emb_norm is not None and self.train_mean is not None

        x = np.asarray(emb, dtype=np.float64)
        n = len(x)
        scores: dict[str, np.ndarray] = {}

        # 1. Shared Ledoit-Wolf Mahalanobis
        scores["maha"] = _mahalanobis_min(x, self.class_means, self.shared_prec)

        # 2. Shared Ledoit-Wolf Mahalanobis on L2-normalized embeddings
        x_l2 = _l2_normalize(x)
        scores["maha_l2"] = _mahalanobis_min(x_l2, self.class_means_l2, self.shared_prec_l2)

        # 3. Per-Class OAS Shrinkage Mahalanobis
        pcc_sq = np.empty((n, self.num_classes), dtype=np.float64)
        for c in range(self.num_classes):
            diff = x - self.class_means[c]
            pcc_sq[:, c] = np.sum((diff @ self.per_class_precs[c]) * diff, axis=1)
        scores["maha_pcc"] = np.sqrt(np.maximum(pcc_sq.min(axis=1), 0.0))

        # 4. Pure ViM Orthogonal Residual Norm ||x^{P^perp}||_2
        xc = x - self.vim_origin[None, :]
        proj = (xc @ self.vim_basis) @ self.vim_basis.T
        scores["vim_resid"] = np.linalg.norm(xc - proj, axis=-1)

        # 5. Cosine k-NN (k=20) and Multi-k Cosine k-NN (avg k in {10, 20, 50})
        all_ks = sorted(set(self.knn_multi_ks) | {self.knn_k})
        knn_map = _knn_distances_multi(x, self.train_emb_norm, ks=all_ks)
        scores["knn"] = knn_map[self.knn_k]
        scores["knn_multi"] = np.mean([knn_map[k] for k in self.knn_multi_ks], axis=0)

        # 6. Intermediate layer (emb_mid) Mahalanobis + k-NN
        if self.has_mid and emb_mid is not None:
            assert self.mid_class_means is not None and self.mid_shared_prec is not None
            assert self.mid_train_emb_norm is not None
            xm = np.asarray(emb_mid, dtype=np.float64)
            scores["mid_maha"] = _mahalanobis_min(xm, self.mid_class_means, self.mid_shared_prec)
            scores["mid_knn"] = _knn_distances_multi(xm, self.mid_train_emb_norm, ks=(self.knn_k,))[self.knn_k]

        # 7. Fast Decision Boundary Distance (fDBD, ICML 2024) — negated so HIGHER = MORE OOD
        if self.head_weight is not None and self.pair_w_norms is not None:
            if logits is not None:
                l = np.asarray(logits, dtype=np.float64)
            else:
                assert self.head_bias is not None
                l = x @ self.head_weight.T + self.head_bias[None, :]
            preds = l.argmax(axis=-1)
            z_max = l[np.arange(n), preds]  # (N,)
            # Distance to every other class boundary: (z_max - z_j) / ||w_pred - w_j||_2
            margins = np.maximum(z_max[:, None] - l, 0.0)  # (N, K)
            denom_w = self.pair_w_norms[preds]  # (N, K), diag is >=1e-8 (margin is 0 on diag)
            bd_dists = margins / denom_w
            mean_bd = bd_dists.sum(axis=-1) / float(max(self.num_classes - 1, 1))
            feat_dev = np.maximum(np.linalg.norm(x - self.train_mean[None, :], axis=-1), 1e-6)
            scores["fdbd"] = -(mean_bd / feat_dev)

        return scores


def run_ood_sign_assertions() -> None:
    """Automated unit test verifying HIGHER = MORE OOD across all geometric signals + disagreement."""
    rng = np.random.default_rng(1234)
    num_classes, dim, n_per_cls = 5, 64, 120

    centers = np.zeros((num_classes, dim), dtype=np.float64)
    for c in range(num_classes):
        centers[c, c * 3 : (c + 1) * 3] = 6.0

    w = centers * 0.8
    b = np.zeros(num_classes, dtype=np.float64)

    tr_emb, tr_y = [], []
    for c in range(num_classes):
        noise = rng.normal(0.0, 0.35, size=(n_per_cls, dim))
        noise[:, 16:] *= 0.05
        tr_emb.append(centers[c] + noise)
        tr_y.append(np.full(n_per_cls, c, dtype=np.int64))
    tr_emb = np.concatenate(tr_emb, axis=0)
    tr_y = np.concatenate(tr_y, axis=0)
    tr_logits = tr_emb @ w.T + b

    # Synthetic mid features (same structure + extra orthogonal spread)
    tr_mid = tr_emb * 0.7 + rng.normal(0.0, 0.05, size=tr_emb.shape)

    id_emb = np.concatenate(
        [
            centers[c] + rng.normal(0.0, 0.35, size=(30, dim)) * np.r_[np.ones(16), np.full(dim - 16, 0.05)]
            for c in range(num_classes)
        ],
        axis=0,
    )
    id_logits = id_emb @ w.T + b
    id_mid = id_emb * 0.7 + rng.normal(0.0, 0.05, size=id_emb.shape)

    ood_emb = rng.normal(0.0, 0.5, size=(150, dim))
    ood_emb[:, 16:32] += 4.5
    ood_logits = ood_emb @ w.T + b
    ood_mid = ood_emb * 0.7 + rng.normal(0.0, 0.05, size=ood_emb.shape)

    det = BackboneOODDetector(num_classes=num_classes, knn_k=15, knn_multi_ks=(5, 15, 30)).fit(
        train_emb=tr_emb,
        train_labels=tr_y,
        train_logits=tr_logits,
        head_weight=w,
        head_bias=b,
        val_logits=id_logits,
        val_labels=np.repeat(np.arange(num_classes), 30),
        train_emb_mid=tr_mid,
    )
    id_scores = det.score(id_emb, id_logits, emb_mid=id_mid)
    ood_scores = det.score(ood_emb, ood_logits, emb_mid=ood_mid)

    for key in SIGNAL_NAMES:
        assert key in id_scores, f"Missing signal '{key}'"
        m_id = float(np.mean(id_scores[key]))
        m_ood = float(np.mean(ood_scores[key]))
        assert np.all(np.isfinite(id_scores[key])) and np.all(np.isfinite(ood_scores[key])), f"Non-finite in {key}"
        assert m_ood > m_id, f"Sign violation in '{key}': mean_ood={m_ood:.4f} <= mean_id={m_id:.4f}"

    # Verify frozen mode (no head / no logits)
    det_f = BackboneOODDetector(num_classes=num_classes, knn_k=15, knn_multi_ks=(5, 15, 30)).fit(
        train_emb=tr_emb, train_labels=tr_y, train_emb_mid=tr_mid
    )
    id_f = det_f.score(id_emb, emb_mid=id_mid)
    ood_f = det_f.score(ood_emb, emb_mid=ood_mid)
    for key in GEOM_FINAL_SIGNALS + GEOM_MID_SIGNALS:
        assert float(np.mean(ood_f[key])) > float(np.mean(id_f[key])), f"Frozen sign violation in '{key}'"

    # Verify cross-model disagreement sign
    p1_id = softmax_np(id_logits, temperature=det.temperature)
    p2_id = softmax_np(id_logits + rng.normal(0, 0.05, id_logits.shape), temperature=det.temperature)
    p1_ood = softmax_np(ood_logits, temperature=det.temperature)
    p2_ood = softmax_np(ood_logits + rng.normal(0, 2.5, ood_logits.shape), temperature=det.temperature)
    assert cross_model_disagreement([p1_ood, p2_ood]).mean() > cross_model_disagreement([p1_id, p2_id]).mean()
