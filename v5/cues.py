"""Production per-sample cues stacked on top of a fused OOD score (ported from v5/analysis.py, no test data in any fit).

Final score of the shipped run ("S_final"):
    S0 = blocks[base_fusion]                              (from the v5 bank)
    S1 = (1 - phys_w) * S0 + phys_w * Cal(phys_lacks)     C_phys : one-sided class-consistency physics under the PREDICTED class
    S2 = S1 - nuis_lam * (g(nuisance) - g_mean)           C_nuis : conditional calibration on image nuisance (kNN fitted on val knowns)
Hygiene (C_hyg) is not a score term: it drops the most mislabeled-looking train images from the bank fit (select_final).

Everything is fitted on train / val only; at inference each sample needs only its own pixels + the stored bank tensors.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from typing import Any

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor

from config import KNOWN_CLASSES
from ood_scoring import RankProbitCalibrator, _fixed_shrink_precision, _l2_normalize

# ---------------------------------------------------------------------------
# Nuisance features (pixels only)
# ---------------------------------------------------------------------------

_YY, _XX = np.mgrid[0:256, 0:256].astype(np.float32)
_RR = np.hypot(_YY - 127.5, _XX - 127.5)
_BORDER = _RR >= 112
_FRAME = (_YY < 10) | (_YY >= 246) | (_XX < 10) | (_XX >= 246)

NUISANCE_COLS = ["sky_level", "sky_noise", "log_flux", "log_main_area", "centre_offset_px", "edge_truncated",
                 "frame_flux_frac", "n_point_sources", "n_neighbours", "main_flux_frac", "outer_peak_ratio",
                 "sky_gradient", "red_blue_color"]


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


def nuisance_array(images: np.ndarray, threads: int | None = None) -> np.ndarray:
    with ThreadPoolExecutor(threads or os.cpu_count() or 4) as ex:
        return np.asarray(list(ex.map(_nuisance_one, (images[i] for i in range(len(images))), chunksize=64)), np.float32)


def nuisance_features(images: np.ndarray, cache: Any = None, threads: int | None = None) -> pd.DataFrame:
    if cache is not None and cache.is_file():
        arr = np.load(cache)
        if arr.shape == (len(images), len(NUISANCE_COLS)):
            return pd.DataFrame(arr, columns=NUISANCE_COLS)
    arr = nuisance_array(images, threads)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, arr)
    return pd.DataFrame(arr, columns=NUISANCE_COLS)


# ---------------------------------------------------------------------------
# C_phys: one-sided class-consistency (fitted on train, scored under the predicted class)
# ---------------------------------------------------------------------------

def fit_phys(a_tr: np.ndarray, y_tr: np.ndarray, top_k: int = 8) -> dict[str, np.ndarray]:
    """a_tr: Yeo-Johnson-scaled astro-88 of train. Per class: robust median/MAD, the top_k most discriminative features
    (vs the other classes) and the sign of the class-vs-rest shift."""
    n_cls = len(KNOWN_CLASSES)
    med, mad, disc, sign = [], [], [], []
    for c in range(n_cls):
        x, xo = a_tr[y_tr == c], a_tr[y_tr != c]
        m = np.median(x, 0)
        med.append(m)
        mad.append(np.median(np.abs(x - m), 0) * 1.4826 + 1e-6)
        d = (x.mean(0) - xo.mean(0)) / np.sqrt(0.5 * (x.var(0) + xo.var(0)) + 1e-9)
        disc.append(np.argsort(-np.abs(d))[:top_k])
        sign.append(np.sign(d))
    return {"phys__med": np.stack(med).astype(np.float32), "phys__mad": np.stack(mad).astype(np.float32),
            "phys__disc": np.stack(disc).astype(np.int64), "phys__sign": np.stack(sign).astype(np.float32)}


def score_phys(st: dict[str, np.ndarray], a: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """phys_lacks: mean over the class's discriminative features of one-sided 'lacks this class's trait' (robust z, clipped)."""
    out = np.zeros(len(a), np.float64)
    for c in range(len(KNOWN_CLASSES)):
        m = pred == c
        if not np.any(m):
            continue
        z = (a[m] - st["phys__med"][c]) / st["phys__mad"][c]
        d = st["phys__disc"][c]
        out[m] = np.mean(np.clip(-st["phys__sign"][c][d] * z[:, d], 0, 10), 1)
    return out


# ---------------------------------------------------------------------------
# C_nuis: z - lam * (E[z | nuisance] - mean)  with E fitted on val knowns
# ---------------------------------------------------------------------------

def _nuis_norm(nu: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return ((nu - mu) / sd).astype(np.float64)


def fit_nuis(nu_va: np.ndarray, z_va: np.ndarray, k: int = 150, seed: int = 0) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Returns (state, g_va_centered). g_va is 5-fold cross-fitted so the val score distribution (which sets tau) is honest."""
    mu, sd = nu_va.mean(0), nu_va.std(0) + 1e-9
    xv = _nuis_norm(nu_va, mu, sd)
    kk = int(min(k, len(xv) // 3))
    g_va = np.empty(len(xv))
    for tr_i, ho_i in KFold(5, shuffle=True, random_state=seed).split(xv):
        g_va[ho_i] = KNeighborsRegressor(kk, weights="distance").fit(xv[tr_i], z_va[tr_i]).predict(xv[ho_i])
    g_mean = float(g_va.mean())
    st = {"nuis__mu": mu.astype(np.float64), "nuis__sd": sd.astype(np.float64), "nuis__xv": xv.astype(np.float32),
          "nuis__zv": np.asarray(z_va, np.float64), "nuis__k": np.array([kk], np.int64), "nuis__gmean": np.array([g_mean])}
    return st, g_va - g_mean


def g_nuis(st: dict[str, np.ndarray], nu: np.ndarray) -> np.ndarray:
    xt = _nuis_norm(nu, st["nuis__mu"], st["nuis__sd"])
    knn = KNeighborsRegressor(int(st["nuis__k"][0]), weights="distance").fit(st["nuis__xv"].astype(np.float64), st["nuis__zv"])
    return knn.predict(xt) - float(st["nuis__gmean"][0])


# ---------------------------------------------------------------------------
# C_hyg: label-margin OOF (suspicious train images)
# ---------------------------------------------------------------------------

def label_margin_oof(t_emb: np.ndarray, y: np.ndarray, n_folds: int = 5, lam: float = 0.10, seed: int = 0) -> np.ndarray:
    """OOF (distance to own-label class mean) - (distance to nearest other class mean) in CL2N(T) space; > 0 = suspicious."""
    x = _l2_normalize(t_emb.astype(np.float64) - t_emb.mean(0))
    n_cls = len(KNOWN_CLASSES)
    margin = np.empty(len(x))
    for tr_i, ho_i in KFold(n_folds, shuffle=True, random_state=seed).split(x):
        means = np.stack([x[tr_i][y[tr_i] == c].mean(0) for c in range(n_cls)])
        prec = _fixed_shrink_precision(x[tr_i] - means[y[tr_i]], lam)
        d = np.stack([np.sqrt(np.maximum(np.sum(((x[ho_i] - means[c]) @ prec) * (x[ho_i] - means[c]), 1), 0))
                      for c in range(n_cls)], 1)
        own = d[np.arange(len(ho_i)), y[ho_i]]
        d[np.arange(len(ho_i)), y[ho_i]] = np.inf
        margin[ho_i] = own - d.min(1)
    return margin


def keep_mask(margin: np.ndarray, y: np.ndarray, drop_frac: float) -> np.ndarray:
    keep = np.ones(len(margin), bool)
    for c in range(len(KNOWN_CLASSES)):
        ix = np.where(y == c)[0]
        keep[ix[np.argsort(-margin[ix])[: int(round(drop_frac * len(ix)))]]] = False
    return keep


# ---------------------------------------------------------------------------
# Composition (identical at fit time, evaluation time and predict time)
# ---------------------------------------------------------------------------

def compose(post: dict[str, Any], tensors: dict[str, np.ndarray], blocks: dict[str, np.ndarray], pred: np.ndarray,
            astro_scaled: np.ndarray, nuis: np.ndarray | None, phys_cal: RankProbitCalibrator | None) -> np.ndarray:
    s = np.asarray(blocks[post["base_fusion"]], np.float64)
    w = float(post.get("phys_w", 0.0))
    if w > 0.0:
        assert phys_cal is not None
        s = (1.0 - w) * s + w * phys_cal.transform(score_phys(tensors, astro_scaled, pred))
    lam = float(post.get("nuis_lam", 0.0))
    if lam > 0.0:
        assert nuis is not None
        s = s - lam * g_nuis(tensors, nuis)
    return s


def post_to_meta(post: dict[str, Any]) -> str:
    return json.dumps(post)
