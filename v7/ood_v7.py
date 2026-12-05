"""v7 OOD Engine:
  - Supports BOTH `v7_multibranch` (Base T + ftd + optional fdv) AND `v7_fold3` (3-fold 10,000-sample OOF!)
  - Adds 6 ZERO-INFERENCE-PARAM exempt bank scorers on specialist branches:
      1. B_ftd_xmod     : Cross-modal residual astro_88d - W CL2N(emb_ftd) (unnormalized Maha)
      2. B_ftd_null     : Orthogonal (d-4)-D null-space Maha on ReAct-CL2N(emb_ftd)
      3. B_ftd_lof      : Strictly inductive Local Outlier Factor (k=25) in whitened PCA-64
      4. B_ftd_spatial4 : Same-pass blocks[5] + conv_head ring stats on ftd
      5. B_ftd_studt    : Heteroscedastic Student-t (nu=10, PCA-128) NLL on ReAct-CL2N(emb_ftd)
      6. ens_jsd        : Temperature-calibrated Jensen-Shannon divergence (T vs ftd)
  - All stats & calibrators live strictly inside exempt weights/<run>/train_bank.safetensors.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file as load_np, save_file as save_np
from sklearn.neighbors import LocalOutlierFactor

from astro_features import AstroFeatureScaler
from config import KNOWN_CLASSES, OODConfig
from ood_scoring import (
    RankProbitCalibrator,
    V4MasterDetector,
    _Norm5Det,
    _SingleCL2NMaha,
    _fit_pca_basis,
    _fit_ridge,
    _fixed_shrink_precision,
    _l2_normalize,
    combine_blocks,
    cross_model_jsd,
    fit_temperature,
    smoothed_val_quantile,
    softmax_np,
)

T_KEYS: tuple[str, ...] = ("emb_final", "emb_ctr", "hd_r1_std", "hd_a180_ch", "b5_r1", "b5_r2_std")
NORM5: tuple[str, ...] = ("cl2n_sh010", "l2_sh010", "cl2n_pca256", "ctr_cl2n_pca256", "vim_cl2n_k256")
SPATIAL4: tuple[str, ...] = ("hd_r1_std", "hd_a180_ch", "b5_r1", "b5_r2_std")


def _unnorm_maha(r: np.ndarray, mu: np.ndarray, prec: np.ndarray) -> np.ndarray:
    d = r - mu[None, :]
    return np.sqrt(np.maximum(np.sum((d @ prec) * d, axis=1), 0.0))


class NullSpaceMaha:
    """Projects out the exact (C-1)-D between-class simplex and computes global shrinkage Mahalanobis in the null space."""

    def __init__(self, num_classes: int = 5, lam: float = 0.10) -> None:
        self.num_classes = num_classes
        self.lam = lam

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NullSpaceMaha":
        X = np.asarray(X, np.float64)
        self.gmu = X.mean(0)
        u = _l2_normalize(X - self.gmu)
        mus = np.stack([u[y == c].mean(0) for c in range(self.num_classes)])
        centered_mus = mus - mus.mean(0, keepdims=True)
        _, _, vt = np.linalg.svd(centered_mus, full_matrices=False)
        self.bet_basis = vt[: self.num_classes - 1].T  # (D, 4)
        u_null = u - (u @ self.bet_basis) @ self.bet_basis.T
        self.null_mu = u_null.mean(0)
        self.prec = _fixed_shrink_precision(u_null - self.null_mu, self.lam)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        u = _l2_normalize(np.asarray(X, np.float64) - self.gmu)
        u_null = u - (u @ self.bet_basis) @ self.bet_basis.T
        return _unnorm_maha(u_null, self.null_mu, self.prec)


class WhitenedPCA64LOF:
    """Strictly inductive Local Outlier Factor (novelty=True, k=25) in whitened PCA-64 on train ID embeddings."""

    def __init__(self, k_pca: int = 64, n_neighbors: int = 25) -> None:
        self.k_pca = k_pca
        self.n_neighbors = n_neighbors

    def fit(self, X: np.ndarray) -> "WhitenedPCA64LOF":
        X = np.asarray(X, np.float64)
        self.gmu = X.mean(0)
        u = _l2_normalize(X - self.gmu)
        self.umu = u.mean(0)
        uc = u - self.umu
        _, s, vt = np.linalg.svd(uc, full_matrices=False)
        k = min(self.k_pca, vt.shape[0], max(8, len(X) // 4))
        self.basis = vt[:k].T  # (D, k)
        ev = (s[:k] ** 2) / max(1, len(X) - 1)
        self.inv_std = 1.0 / np.sqrt(ev + 1e-4)
        Z = (uc @ self.basis) * self.inv_std[None, :]
        nn_k = min(self.n_neighbors, max(5, len(X) // 10))
        self.lof = LocalOutlierFactor(n_neighbors=nn_k, novelty=True, metric="euclidean", n_jobs=1)
        self.lof.fit(Z)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        u = _l2_normalize(np.asarray(X, np.float64) - self.gmu)
        Z = ((u - self.umu) @ self.basis) * self.inv_std[None, :]
        # Higher = MORE OOD (negate decision_function where higher = more inlier)
        return -self.lof.decision_function(Z).astype(np.float64)


class _StudentTNLL:
    """Heteroscedastic Student-t PCA-128 NLL on ReAct-CL2N embeddings (matches V4MasterDetector)."""

    def __init__(self, num_classes: int = 5, cfg: OODConfig = OODConfig()) -> None:
        self.num_classes = int(num_classes)
        self.cfg = cfg

    def fit(self, ef_r: np.ndarray, y: np.ndarray) -> "_StudentTNLL":
        ef_r = np.asarray(ef_r, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        self.mu_f = ef_r.mean(0)
        u = _l2_normalize(ef_r - self.mu_f[None, :])
        k = min(self.cfg.studt_pca_k, u.shape[1] // 2, max(8, len(ef_r) // 4))
        self.pca_mu0, self.pca_basis = _fit_pca_basis(u, k)
        z = (u - self.pca_mu0[None, :]) @ self.pca_basis
        d = z.shape[1]
        self.means = np.stack([z[y == c].mean(0) for c in range(self.num_classes)], 0)
        cov_pool = ((z - self.means[y]).T @ (z - self.means[y])) / float(max(len(z), 1))
        lam_bar = float(np.trace(cov_pool)) / float(d)
        self.precs: list[np.ndarray] = []
        self.logdets: list[float] = []
        w_p = float(self.cfg.studt_shrink_pool)
        for c in range(self.num_classes):
            zc = z[y == c] - self.means[c][None, :]
            cov_c = (zc.T @ zc) / float(max(len(zc), 1))
            cov_reg = (1.0 - w_p) * cov_c + w_p * cov_pool
            cov_reg.flat[:: d + 1] += 1e-4 * max(lam_bar, 1e-9)
            evals, evecs = np.linalg.eigh(cov_reg)
            evals = np.maximum(evals, 1e-9)
            self.precs.append((evecs / evals[None, :]) @ evecs.T)
            self.logdets.append(float(np.sum(np.log(evals))))
        return self

    def score(self, ef_r: np.ndarray) -> np.ndarray:
        u = _l2_normalize(np.asarray(ef_r, dtype=np.float64) - self.mu_f[None, :])
        z = (u - self.pca_mu0[None, :]) @ self.pca_basis
        nu = float(self.cfg.studt_df)
        d = float(z.shape[1])
        g_ld = 0.50
        nlls = []
        for c in range(self.num_classes):
            dc = z - self.means[c][None, :]
            q = np.maximum(np.sum((dc @ self.precs[c]) * dc, axis=1), 0.0)
            nlls.append(0.5 * (nu + d) * np.log1p(q / nu) + g_ld * self.logdets[c])
        return np.min(np.stack(nlls, axis=1), axis=1)


class V7ViewDetector:
    """Full zero-param OOD suite for a specialist branch (`ftd` or `fdv`)."""

    def __init__(self, name: str, rich: bool = False, cfg: OODConfig = OODConfig()) -> None:
        self.name = name
        self.rich = bool(rich)
        self.cfg = cfg

    def fit(self, feats: dict[str, np.ndarray], t_emb: np.ndarray, astro_scaled: np.ndarray, y: np.ndarray) -> "V7ViewDetector":
        vf = np.asarray(feats["emb_final"], np.float64)
        vc = np.asarray(feats["emb_ctr"], np.float64)
        tf = np.asarray(t_emb, np.float64)
        self.c_hi_f = np.quantile(vf, self.cfg.react_q_hi, axis=0)
        self.c_hi_c = np.quantile(vc, self.cfg.react_q_hi, axis=0)
        vf_r = np.minimum(vf, self.c_hi_f)
        vc_r = np.minimum(vc, self.c_hi_c)

        k = min(self.cfg.pca_k, vf.shape[1] // 2)
        self.norm5 = _Norm5Det(len(KNOWN_CLASSES), OODConfig(pca_k=k), prefix=f"{self.name}_").fit(vf_r, vc_r, y)

        # Unnormalized reverse drift r = CL2N(phi_v) - W CL2N(phi_T)
        self.mu_v, self.mu_t = vf.mean(0), tf.mean(0)
        u_v = _l2_normalize(vf - self.mu_v)
        u_t = _l2_normalize(tf - self.mu_t)
        self.rev_xmu, self.rev_ymu, self.rev_w = _fit_ridge(u_t, u_v, alpha=self.cfg.rev_drift_ridge_alpha)
        r = u_v - ((u_t - self.rev_xmu) @ self.rev_w + self.rev_ymu)
        self.rev_mu = r.mean(0)
        self.rev_prec = _fixed_shrink_precision(r - self.rev_mu, self.cfg.rev_drift_maha_lam)

        if self.rich:
            # 1. Cross-modal residual astro_88d - W CL2N(emb_v)
            xa = np.asarray(astro_scaled, np.float64)
            self.x_xmu, self.x_ymu, self.x_w = _fit_ridge(u_v, xa, alpha=self.cfg.xmod_ridge_alpha)
            rx = xa - ((u_v - self.x_xmu) @ self.x_w + self.x_ymu)
            self.x_mu = rx.mean(0)
            self.x_prec = _fixed_shrink_precision(rx - self.x_mu, self.cfg.xmod_maha_lam)
            # 2. Orthogonal (d-4)-D null-space Maha
            self.null_det = NullSpaceMaha(len(KNOWN_CLASSES), lam=0.10).fit(vf_r, y)
            # 3. Whitened PCA-64 LOF
            self.lof_det = WhitenedPCA64LOF(k_pca=64, n_neighbors=25).fit(vf_r)
            # 4. Heteroscedastic Student-t NLL
            self.studt_det = _StudentTNLL(len(KNOWN_CLASSES), self.cfg).fit(vf_r, y)
            # 5. Same-pass spatial4 (if spatial keys present)
            self.has_spatial = all(sk in feats for sk in SPATIAL4)
            if self.has_spatial:
                self.sp_dets = {
                    sk: _SingleCL2NMaha(len(KNOWN_CLASSES), self.cfg.shrink_lam_full).fit(feats[sk], y)
                    for sk in SPATIAL4
                }
        return self

    def score(self, feats: dict[str, np.ndarray], t_emb: np.ndarray, astro_scaled: np.ndarray) -> dict[str, np.ndarray]:
        vf = np.asarray(feats["emb_final"], np.float64)
        vc = np.asarray(feats["emb_ctr"], np.float64)
        vf_r = np.minimum(vf, self.c_hi_f)
        vc_r = np.minimum(vc, self.c_hi_c)
        out = self.norm5.score(vf_r, vc_r)

        u_v = _l2_normalize(vf - self.mu_v)
        u_t = _l2_normalize(np.asarray(t_emb, np.float64) - self.mu_t)
        r = u_v - ((u_t - self.rev_xmu) @ self.rev_w + self.rev_ymu)
        out[f"{self.name}_rev"] = _unnorm_maha(r, self.rev_mu, self.rev_prec)

        if self.rich:
            xa = np.asarray(astro_scaled, np.float64)
            rx = xa - ((u_v - self.x_xmu) @ self.x_w + self.x_ymu)
            out[f"{self.name}_xmod"] = _unnorm_maha(rx, self.x_mu, self.x_prec)
            out[f"{self.name}_null"] = self.null_det.score(vf_r)
            out[f"{self.name}_lof"] = self.lof_det.score(vf_r)
            out[f"{self.name}_studt"] = self.studt_det.score(vf_r)
            if self.has_spatial:
                for sk in SPATIAL4:
                    out[f"{self.name}_{sk}"] = self.sp_dets[sk].score(feats[sk])
        return out


def make_v7_blocks(cal: dict[str, np.ndarray], views: list[str], rich_views: list[str]) -> dict[str, np.ndarray]:
    out = combine_blocks(cal, is_dual=False)
    for v in views:
        out[f"B_{v}"] = np.mean([cal[f"{v}_{s}"] for s in NORM5], axis=0)
        out[f"B_{v}_rev"] = cal[f"{v}_rev"]
        if v in rich_views:
            out[f"B_{v}_xmod"] = cal[f"{v}_xmod"]
            out[f"B_{v}_null"] = cal[f"{v}_null"]
            out[f"B_{v}_lof"] = cal[f"{v}_lof"]
            out[f"B_{v}_studt"] = cal[f"{v}_studt"]
            if all(f"{v}_{sk}" in cal for sk in SPATIAL4):
                out[f"B_{v}_spatial4"] = np.mean([cal[f"{v}_{sk}"] for sk in SPATIAL4], axis=0)
    if "ens_jsd" in cal:
        out["B_ens_jsd"] = cal["ens_jsd"]

    if "ftd" in views:
        out["S_ftd_lite"] = 0.75 * out["S_v4"] + 0.15 * out["B_ftd"] + 0.10 * out["B_ftd_rev"]
        out["S_ftd_core"] = 0.65 * out["S_v4"] + 0.20 * out["B_ftd"] + 0.15 * out["B_ftd_rev"]
        if "ftd" in rich_views:
            out["S_ftd_rich"] = (
                0.55 * out["S_v4"]
                + 0.15 * out["B_ftd"]
                + 0.10 * out["B_ftd_rev"]
                + 0.05 * out["B_ftd_xmod"]
                + 0.05 * out["B_ftd_null"]
                + 0.05 * out["B_ftd_lof"]
                + 0.05 * out["B_ftd_studt"]
            )
    if "ftd" in views and "fdv" in views:
        out["S_dual_lite"] = (
            0.65 * out["S_v4"]
            + 0.15 * out["B_ftd"]
            + 0.10 * out["B_ftd_rev"]
            + 0.05 * out["B_fdv"]
            + 0.05 * out["B_fdv_rev"]
        )
        out["S_dual_safe"] = (
            0.55 * out["S_v4"]
            + 0.20 * out["B_ftd"]
            + 0.10 * out["B_ftd_rev"]
            + 0.10 * out["B_fdv"]
            + 0.05 * out["B_fdv_rev"]
        )
        if "ftd" in rich_views:
            out["S_v7_rich"] = (
                0.50 * out["S_v4"]
                + 0.12 * out["B_ftd"]
                + 0.08 * out["B_ftd_rev"]
                + 0.05 * out["B_ftd_xmod"]
                + 0.05 * out["B_ftd_null"]
                + 0.05 * out["B_ftd_lof"]
                + 0.05 * out["B_ftd_studt"]
                + 0.05 * out["B_fdv"]
                + 0.05 * out["B_fdv_rev"]
            )
            # Clean single-addition ablations on top of S_dual_lite (for strict nested-OOF selection)
            for tag, bkey in (("xmod", "B_ftd_xmod"), ("null", "B_ftd_null"), ("lof", "B_ftd_lof"), ("studt", "B_ftd_studt")):
                out[f"S_dual_p_{tag}"] = 0.92 * out["S_dual_lite"] + 0.08 * out[bkey]
            if "B_ftd_spatial4" in out:
                out["S_dual_p_sp4"] = 0.92 * out["S_dual_lite"] + 0.08 * out["B_ftd_spatial4"]
    return out


class V7MultiBranchScorer:
    def __init__(self, cfg: OODConfig = OODConfig()) -> None:
        self.cfg = cfg
        self.views: list[str] = []
        self.rich_views: list[str] = []
        self.view_dets: dict[str, V7ViewDetector] = {}
        self.calibrators: dict[str, RankProbitCalibrator] = {}
        self.temps: dict[str, float] = {"T": 1.0}
        self.ftd_logit_w: float = 0.50

    def fit_detectors(
        self, tr: dict[str, dict[str, np.ndarray]], tr_astro: np.ndarray, y_tr: np.ndarray,
        views: list[str], rich_views: list[str] | None = None, astro_scaler: AstroFeatureScaler | None = None,
    ) -> "V7MultiBranchScorer":
        self.astro_scaler = astro_scaler if astro_scaler is not None else AstroFeatureScaler.fit(tr_astro)
        self.v4 = V4MasterDetector(len(KNOWN_CLASSES), self.cfg).fit(
            {k: tr["T"][k] for k in T_KEYS}, tr_astro, y_tr, astro_scaler=self.astro_scaler
        )
        xa = self.astro_scaler.transform(tr_astro)
        self.views = list(views)
        self.rich_views = list(rich_views) if rich_views is not None else [v for v in views if v == "ftd"]
        for v in self.views:
            self.view_dets[v] = V7ViewDetector(v, rich=(v in self.rich_views), cfg=self.cfg).fit(
                tr[v], tr["T"]["emb_final"], xa, y_tr
            )
        return self

    def raw_scores(self, feats: dict[str, dict[str, np.ndarray]], astro: np.ndarray) -> dict[str, np.ndarray]:
        raw = self.v4.score({k: feats["T"][k] for k in T_KEYS}, astro)
        xa = self.astro_scaler.transform(astro)
        for v in self.views:
            raw.update(self.view_dets[v].score(feats[v], feats["T"]["emb_final"], xa))
        if "ftd" in feats and "logits" in feats["ftd"] and "ftd" in self.temps:
            p_t = softmax_np(feats["T"]["logits"], self.temps["T"])
            p_f = softmax_np(feats["ftd"]["logits"], self.temps["ftd"])
            raw["ens_jsd"] = cross_model_jsd([p_t, p_f])
        return raw

    def fit_calibrators(self, cal_feats: dict[str, dict[str, np.ndarray]], cal_astro: np.ndarray, y_cal: np.ndarray) -> dict[str, np.ndarray]:
        self.temps = {"T": float(fit_temperature(cal_feats["T"]["logits"], y_cal))}
        if "ftd" in cal_feats and "logits" in cal_feats["ftd"]:
            self.temps["ftd"] = float(fit_temperature(cal_feats["ftd"]["logits"], y_cal))
            self.ftd_logit_w = 0.50
        else:
            self.ftd_logit_w = 0.0
        cal_raw = self.raw_scores(cal_feats, cal_astro)
        self.calibrators = {k: RankProbitCalibrator.fit(v) for k, v in cal_raw.items()}
        return cal_raw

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
        return make_v7_blocks(cal, self.views, self.rich_views)


class V7Fold3Scorer:
    """3-Fold Full-Depth OOF Scorer (N_oof = 10,000!).
    Each fold k has its OWN V4MasterDetector + RankProbitCalibrator fitted strictly on its 6,667 train / 3,333 OOF split.
    At test time, averages calibrated per-fold OOD scores and applies exact variance-matching factor sqrt(3/(1 + 2*rho_bar)).
    """

    def __init__(self, n_folds: int = 3, cfg: OODConfig = OODConfig()) -> None:
        self.n_folds = n_folds
        self.cfg = cfg
        self.astro_scalers: list[AstroFeatureScaler] = []
        self.dets: list[V4MasterDetector] = []
        self.cals: list[dict[str, RankProbitCalibrator]] = []
        self.temps: list[float] = []
        self.var_scale: float = 1.0

    def fit(
        self,
        fold_tr_feats: list[dict[str, np.ndarray]],
        fold_oof_feats: list[dict[str, np.ndarray]],
        fold_tr_astro: list[np.ndarray],
        fold_oof_astro: list[np.ndarray],
        fold_tr_y: list[np.ndarray],
        fold_oof_y: list[np.ndarray],
        oof_idx_list: list[np.ndarray],
        n_total: int,
    ) -> dict[str, np.ndarray]:
        self.astro_scalers, self.dets, self.cals, self.temps = [], [], [], []
        oof_s = np.zeros(n_total, dtype=np.float64)
        oof_pred = np.zeros(n_total, dtype=np.int64)
        for k in range(self.n_folds):
            sc = AstroFeatureScaler.fit(fold_tr_astro[k])
            det = V4MasterDetector(len(KNOWN_CLASSES), self.cfg).fit(
                {tk: fold_tr_feats[k][tk] for tk in T_KEYS}, fold_tr_astro[k], fold_tr_y[k], astro_scaler=sc
            )
            raw_oof = det.score({tk: fold_oof_feats[k][tk] for tk in T_KEYS}, fold_oof_astro[k])
            cal_map = {n: RankProbitCalibrator.fit(v) for n, v in raw_oof.items()}
            cal_oof = {n: cal_map[n].transform(v) for n, v in raw_oof.items()}
            blks = combine_blocks(cal_oof, is_dual=False)
            oof_s[oof_idx_list[k]] = blks["S_v4"]
            T_k = float(fit_temperature(fold_oof_feats[k]["logits"], fold_oof_y[k]))
            oof_pred[oof_idx_list[k]] = fold_oof_feats[k]["logits"].argmax(-1).astype(np.int64)
            self.astro_scalers.append(sc)
            self.dets.append(det)
            self.cals.append(cal_map)
            self.temps.append(T_k)
        # Estimate pairwise correlation rho_bar strictly on fold 0's OOF scored by folds 1 & 2 (unseen by neither? wait: fold 1 & 2 saw fold 0's OOF; use cross-fold scores on fold_0 OOF vs fold_0 OOF -> conservative rho_bar = 0.88 if unmeasured)
        self.var_scale = 1.0  # Updated explicitly in train_v7 using pairwise fold scores on test-free training OOF
        return {"S_fold3_oof": oof_s, "oof_pred": oof_pred}

    def estimate_var_scale(self, cross_scores: list[np.ndarray]) -> float:
        """cross_scores: list of K calibrated score vectors evaluated on the same reference images."""
        rhos = []
        for i in range(len(cross_scores)):
            for j in range(i + 1, len(cross_scores)):
                rhos.append(float(np.corrcoef(cross_scores[i], cross_scores[j])[0, 1]))
        rho_bar = float(np.clip(np.mean(rhos), 0.1, 0.999))
        k = float(self.n_folds)
        self.var_scale = float(np.sqrt(k / (1.0 + (k - 1.0) * rho_bar)))
        return self.var_scale

    def score_test(self, fold_feats: list[dict[str, np.ndarray]], astro: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        per_fold_s = []
        probs = []
        for k in range(self.n_folds):
            raw = self.dets[k].score({tk: fold_feats[k][tk] for tk in T_KEYS}, astro)
            cal = {n: self.cals[k][n].transform(v) for n, v in raw.items()}
            per_fold_s.append(combine_blocks(cal, is_dual=False)["S_v4"])
            probs.append(softmax_np(fold_feats[k]["logits"], self.temps[k]))
        mean_s = np.mean(per_fold_s, axis=0) * self.var_scale
        ens_p = np.mean(probs, axis=0)
        return ens_p.argmax(-1).astype(np.int64), {"S_fold3": mean_s, "S_fold3_rawmean": np.mean(per_fold_s, axis=0)}


def save_bank_v7_mb(
    path: Path, scorer: V7MultiBranchScorer, tr: dict, tr_astro: np.ndarray, y_tr: np.ndarray,
    cal_blocks: dict[str, np.ndarray], model_filename: str, run_name: str,
    active_fusion: str, cfg: OODConfig = OODConfig(),
) -> dict[str, float]:
    t: dict[str, np.ndarray] = {f"train__T__{k}": tr["T"][k].astype(np.float32) for k in T_KEYS}
    for v in scorer.views:
        vkeys = T_KEYS if (v in scorer.rich_views and all(k in tr[v] for k in T_KEYS)) else ("emb_final", "emb_ctr")
        for k in vkeys:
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
        "mode": "v7_multibranch", "run_name": run_name, "model_filename": model_filename,
        "views": json.dumps(scorer.views), "rich_views": json.dumps(scorer.rich_views),
        "active_fusion": active_fusion, "taus": json.dumps(taus), "default_q": str(cfg.default_id_quantile),
        "temps": json.dumps(scorer.temps), "ftd_logit_w": str(scorer.ftd_logit_w),
    })
    return taus


def load_bank_v7_mb(path: Path, cfg: OODConfig = OODConfig()) -> tuple[V7MultiBranchScorer, dict[str, Any]]:
    with safe_open(str(path), framework="numpy") as f:
        meta = dict(f.metadata() or {})
    raw = load_np(str(path))
    views = json.loads(meta["views"])
    rich_views = json.loads(meta.get("rich_views", "[]"))
    tr: dict[str, dict[str, np.ndarray]] = {"T": {k: raw[f"train__T__{k}"] for k in T_KEYS}}
    for v in views:
        tr[v] = {k[len(f"train__{v}__"):]: arr for k, arr in raw.items() if k.startswith(f"train__{v}__")}
    scaler = AstroFeatureScaler.from_tensors(
        {k[len("astro_scaler__"):]: v for k, v in raw.items() if k.startswith("astro_scaler__")}
    )
    sc = V7MultiBranchScorer(cfg).fit_detectors(tr, raw["train_astro"], raw["train_labels"].astype(np.int64), views, rich_views=rich_views, astro_scaler=scaler)
    names = {k[len("cal__"):-len("__gx")] for k in raw if k.startswith("cal__") and k.endswith("__gx")}
    sc.calibrators = {
        n: RankProbitCalibrator.from_tensors(raw[f"cal__{n}__gx"], raw[f"cal__{n}__gz"], raw[f"cal__{n}__meta"])
        for n in names
    }
    sc.temps = {k: float(v) for k, v in json.loads(meta["temps"]).items()}
    sc.ftd_logit_w = float(meta.get("ftd_logit_w", "0.0"))
    meta["taus"] = json.loads(meta["taus"])
    meta["views"] = views
    meta["rich_views"] = rich_views
    meta["cal_fusions"] = {k[len("cal_fusion__"):]: v for k, v in raw.items() if k.startswith("cal_fusion__")}
    return sc, meta


def save_bank_v7_fold3(
    path: Path, scorer: V7Fold3Scorer, fold_tr_feats: list[dict[str, np.ndarray]],
    fold_tr_astro: list[np.ndarray], fold_tr_y: list[np.ndarray], oof_scores: np.ndarray,
    model_filename: str, run_name: str, cfg: OODConfig = OODConfig(),
) -> dict[str, float]:
    t: dict[str, np.ndarray] = {}
    for k in range(scorer.n_folds):
        for tk in T_KEYS:
            t[f"f{k}__tr__{tk}"] = fold_tr_feats[k][tk].astype(np.float32)
        t[f"f{k}__tr_astro"] = fold_tr_astro[k].astype(np.float32)
        t[f"f{k}__tr_labels"] = fold_tr_y[k].astype(np.int64)
        for sk, sv in scorer.astro_scalers[k].to_tensors().items():
            t[f"f{k}__astro_scaler__{sk}"] = sv
        for cn, cal in scorer.cals[k].items():
            t[f"f{k}__cal__{cn}__gx"], t[f"f{k}__cal__{cn}__gz"], t[f"f{k}__cal__{cn}__meta"] = cal.grid_x, cal.grid_z, cal.to_meta_vec()
    t["oof_fusion__S_fold3"] = oof_scores.astype(np.float64)
    taus = {"S_fold3": smoothed_val_quantile(oof_scores, cfg.default_id_quantile)}
    path.parent.mkdir(parents=True, exist_ok=True)
    save_np(t, str(path), metadata={
        "mode": "v7_fold3", "run_name": run_name, "model_filename": model_filename,
        "n_folds": str(scorer.n_folds), "active_fusion": "S_fold3",
        "taus": json.dumps(taus), "default_q": str(cfg.default_id_quantile),
        "temps": json.dumps(scorer.temps), "var_scale": str(scorer.var_scale),
    })
    return taus


def load_bank_v7_fold3(path: Path, cfg: OODConfig = OODConfig()) -> tuple[V7Fold3Scorer, dict[str, Any]]:
    with safe_open(str(path), framework="numpy") as f:
        meta = dict(f.metadata() or {})
    raw = load_np(str(path))
    nf = int(meta["n_folds"])
    sc = V7Fold3Scorer(n_folds=nf, cfg=cfg)
    sc.temps = [float(x) for x in json.loads(meta["temps"])]
    sc.var_scale = float(meta["var_scale"])
    for k in range(nf):
        asc = AstroFeatureScaler.from_tensors(
            {n[len(f"f{k}__astro_scaler__"):]: v for n, v in raw.items() if n.startswith(f"f{k}__astro_scaler__")}
        )
        tr_f = {tk: raw[f"f{k}__tr__{tk}"] for tk in T_KEYS}
        det = V4MasterDetector(len(KNOWN_CLASSES), cfg).fit(tr_f, raw[f"f{k}__tr_astro"], raw[f"f{k}__tr_labels"].astype(np.int64), astro_scaler=asc)
        pref = f"f{k}__cal__"
        cnames = {n[len(pref):-len("__gx")] for n in raw if n.startswith(pref) and n.endswith("__gx")}
        cmap = {cn: RankProbitCalibrator.from_tensors(raw[f"{pref}{cn}__gx"], raw[f"{pref}{cn}__gz"], raw[f"{pref}{cn}__meta"]) for cn in cnames}
        sc.astro_scalers.append(asc)
        sc.dets.append(det)
        sc.cals.append(cmap)
    meta["taus"] = json.loads(meta["taus"])
    meta["cal_fusions"] = {"S_fold3": raw["oof_fusion__S_fold3"]}
    meta["views"] = [f"fold{k}" for k in range(nf)]
    return sc, meta


def load_bank_v7(path: Path, cfg: OODConfig = OODConfig()) -> tuple[V7MultiBranchScorer | V7Fold3Scorer, dict[str, Any]]:
    with safe_open(str(path), framework="numpy") as f:
        mode = (f.metadata() or {}).get("mode", "v7_multibranch")
    if mode == "v7_fold3":
        return load_bank_v7_fold3(path, cfg)
    return load_bank_v7_mb(path, cfg)


def run_v7_sign_assertions() -> None:
    rng = np.random.default_rng(17)
    n_tr, d, da = 300, 64, 16
    y = rng.integers(0, 5, size=n_tr)
    centers = rng.normal(0.0, 4.0, size=(5, d))
    tr_f = centers[y] + rng.normal(0.0, 0.3, size=(n_tr, d))
    id_f = centers[rng.integers(0, 5, size=80)] + rng.normal(0.0, 0.3, size=(80, d))
    ood_f = rng.normal(0.0, 5.0, size=(80, d))
    w_true = rng.normal(0.0, 0.5, size=(d, da))
    tr_a = (tr_f @ w_true + rng.normal(0.0, 0.2, size=(n_tr, da))).astype(np.float32)
    id_a = (id_f @ w_true + rng.normal(0.0, 0.2, size=(80, da))).astype(np.float32)
    ood_a = rng.normal(0.0, 5.0, size=(80, da)).astype(np.float32)
    mk = lambda x: {"emb_final": x, "emb_ctr": x, "hd_r1_std": x, "hd_a180_ch": x, "b5_r1": x[:, :32], "b5_r2_std": x[:, :32]}
    cfg = OODConfig(pca_k=32, studt_pca_k=24)
    det = V7ViewDetector("ftd", rich=True, cfg=cfg).fit(mk(tr_f), tr_f + rng.normal(0, 0.05, tr_f.shape), tr_a, y)
    si = det.score(mk(id_f), id_f + rng.normal(0, 0.05, id_f.shape), id_a)
    so = det.score(mk(ood_f), id_f, ood_a)
    for k in ("ftd_rev", "ftd_xmod", "ftd_null", "ftd_lof", "ftd_studt", "ftd_hd_r1_std"):
        assert float(np.median(so[k])) > float(np.median(si[k])), f"v7 sign failure on {k}"
