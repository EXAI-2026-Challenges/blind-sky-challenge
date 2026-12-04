"""Deterministic 40-D per-image classical astrophysical descriptor extractor + Yeo-Johnson scaler.

Strictly per-image inductive: computes rotationally invariant photometric and morphological
descriptors from a single 256x256x3 uint8 RGB galaxy image with zero batch or test-set statistics.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np
from sklearn.preprocessing import PowerTransformer

ASTRO_DIM: int = 40

# Precomputed 256x256 polar coordinate grids (strictly constant across all images)
_H, _W = 256, 256
_YY, _XX = np.mgrid[0:_H, 0:_W].astype(np.float32)
_CY, _CX = (_H - 1) * 0.5, (_W - 1) * 0.5
_DY = _YY - _CY
_DX = _XX - _CX
_RR = np.sqrt(_DX * _DX + _DY * _DY)
_THETA = np.arctan2(_DY, _DX)

_BORDER_MASK = (_RR >= 112.0) | (_YY < 12) | (_YY >= _H - 12) | (_XX < 12) | (_XX >= _W - 12)
_CORE_MASK = _RR <= 20.0
_OUTER_MASK = (_RR > 20.0) & (_RR <= 80.0)
_GAL_APERTURE = _RR <= 90.0
_MID_RING = (_RR >= 14.0) & (_RR <= 75.0)
_CLUMP_RING = (_RR >= 24.0) & (_RR <= 95.0)
_ANNULI_BOUNDS: tuple[tuple[float, float], ...] = (
    (0.0, 8.0),
    (8.0, 16.0),
    (16.0, 32.0),
    (32.0, 56.0),
    (56.0, 88.0),
    (88.0, 120.0),
)
_ANNULI_MASKS = [(_RR >= r0) & (_RR < r1) for r0, r1 in _ANNULI_BOUNDS]
_COS_M = [np.cos(m * _THETA[_MID_RING]) for m in (1, 2, 3, 4)]
_SIN_M = [np.sin(m * _THETA[_MID_RING]) for m in (1, 2, 3, 4)]
_R_GAL_SORTED_IDX = np.argsort(_RR[_GAL_APERTURE])
_R_GAL_SORTED = _RR[_GAL_APERTURE][_R_GAL_SORTED_IDX]
_DX_GAL = _DX[_GAL_APERTURE]
_DY_GAL = _DY[_GAL_APERTURE]


def _gini(values: np.ndarray) -> float:
    v = np.sort(np.abs(values.astype(np.float64)))
    n = len(v)
    s = float(v.sum())
    if n < 2 or s <= 1e-12:
        return 0.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float(np.sum((2.0 * idx - n - 1.0) * v) / (n * s))


def extract_astro_single(image_rgb: np.ndarray) -> np.ndarray:
    """Extract 40 deterministic, rotation-invariant classical astrophysical features from one RGB uint8 image."""
    if image_rgb.shape[:2] != (_H, _W):
        image_rgb = cv2.resize(image_rgb, (_W, _H), interpolation=cv2.INTER_LINEAR)
    x = image_rgb.astype(np.float32) * (1.0 / 255.0)
    r_ch, g_ch, b_ch = x[..., 0], x[..., 1], x[..., 2]

    # 1. Sky background estimation & SNR (5 dims)
    sky_r = float(np.median(r_ch[_BORDER_MASK]))
    sky_g = float(np.median(g_ch[_BORDER_MASK]))
    sky_b = float(np.median(b_ch[_BORDER_MASK]))

    # Sky-subtracted luminance and channels
    rs = np.maximum(r_ch - sky_r, 0.0)
    gs = np.maximum(g_ch - sky_g, 0.0)
    bs = np.maximum(b_ch - sky_b, 0.0)
    lum = (rs + gs + bs) * (1.0 / 3.0)

    border_lum = ((r_ch[_BORDER_MASK] + g_ch[_BORDER_MASK] + b_ch[_BORDER_MASK]) * (1.0 / 3.0))
    sky_lum_med = float(np.median(border_lum))
    sky_mad = float(np.median(np.abs(border_lum - sky_lum_med))) * 1.4826 + 1e-4
    peak_snr = float(np.log1p(float(np.percentile(lum[_CORE_MASK], 99)) / sky_mad))

    # 2. Integrated & aperture photometry + color indices (10 dims)
    eps = 1e-4
    tot_r = float(rs[_GAL_APERTURE].sum())
    tot_g = float(gs[_GAL_APERTURE].sum())
    tot_b = float(bs[_GAL_APERTURE].sum())
    log_tot_r = float(np.log1p(tot_r))
    log_tot_g = float(np.log1p(tot_g))
    log_tot_b = float(np.log1p(tot_b))

    c_r = float(rs[_CORE_MASK].mean()) + eps
    c_g = float(gs[_CORE_MASK].mean()) + eps
    c_b = float(bs[_CORE_MASK].mean()) + eps
    core_rg = float(np.log(c_r / c_g))
    core_gb = float(np.log(c_g / c_b))
    core_rb = float(np.log(c_r / c_b))

    o_r = float(rs[_OUTER_MASK].mean()) + eps
    o_g = float(gs[_OUTER_MASK].mean()) + eps
    o_b = float(bs[_OUTER_MASK].mean()) + eps
    out_rg = float(np.log(o_r / o_g))
    out_gb = float(np.log(o_g / o_b))
    out_rb = float(np.log(o_r / o_b))
    color_grad_rb = core_rb - out_rb

    # 3. Radial curve-of-growth: R20, R50, R80 & Concentration C (4 dims)
    lum_gal = lum[_GAL_APERTURE]
    lum_sorted = lum_gal[_R_GAL_SORTED_IDX]
    cum_flux = np.cumsum(lum_sorted, dtype=np.float64)
    tot_lum = float(cum_flux[-1])
    if tot_lum > 1e-6:
        r20 = float(_R_GAL_SORTED[min(int(np.searchsorted(cum_flux, 0.20 * tot_lum)), len(_R_GAL_SORTED) - 1)])
        r50 = float(_R_GAL_SORTED[min(int(np.searchsorted(cum_flux, 0.50 * tot_lum)), len(_R_GAL_SORTED) - 1)])
        r80 = float(_R_GAL_SORTED[min(int(np.searchsorted(cum_flux, 0.80 * tot_lum)), len(_R_GAL_SORTED) - 1)])
    else:
        r20, r50, r80 = 10.0, 25.0, 50.0
    conc = float(5.0 * np.log10(max(r80, 1.0) / max(r20, 0.5)))

    # 4. Rotational Asymmetry A180, A90 & Smoothness S (3 dims)
    denom_lum = float(lum[_GAL_APERTURE].sum()) + 1e-5
    rot180 = lum[::-1, ::-1]
    rot90 = np.rot90(lum, k=1)
    asym180 = float(np.abs(lum[_GAL_APERTURE] - rot180[_GAL_APERTURE]).sum() / denom_lum)
    asym90 = float(np.abs(lum[_GAL_APERTURE] - rot90[_GAL_APERTURE]).sum() / denom_lum)
    smooth_img = cv2.GaussianBlur(lum, (9, 9), sigmaX=2.5)
    smoothness = float(np.abs(lum[_GAL_APERTURE] - smooth_img[_GAL_APERTURE]).sum() / denom_lum)

    # 5. Gini & M20 (2 dims)
    # Focus Gini & M20 on pixels inside 1.5*R80 (clamped [20, 88]) for clean segmentation
    seg_r = float(np.clip(1.5 * r80, 20.0, 88.0))
    seg_mask = _RR <= seg_r
    seg_flux = lum[seg_mask]
    gini_val = _gini(seg_flux)

    # Flux-weighted centroid & second-order moments inside galaxy aperture
    w_gal = lum_gal.astype(np.float64)
    w_sum = float(w_gal.sum())
    if w_sum > 1e-6:
        mx = float(np.dot(w_gal, _DX_GAL) / w_sum)
        my = float(np.dot(w_gal, _DY_GAL) / w_sum)
        dx_c = _DX_GAL - mx
        dy_c = _DY_GAL - my
        r2_c = dx_c * dx_c + dy_c * dy_c
        m_tot = float(np.dot(w_gal, r2_c))
        # Brightest 20% flux pixels
        order_b = np.argsort(w_gal)[::-1]
        c_b_flux = np.cumsum(w_gal[order_b])
        k20 = max(1, int(np.searchsorted(c_b_flux, 0.20 * w_sum)) + 1)
        idx20 = order_b[:k20]
        m20_num = float(np.dot(w_gal[idx20], r2_c[idx20]))
        m20 = float(np.log10(max(m20_num, 1e-6) / max(m_tot, 1e-6)))

        # Second-order central covariance for ellipticity / axis ratio (5 dims)
        mu_xx = float(np.dot(w_gal, dx_c * dx_c) / w_sum)
        mu_yy = float(np.dot(w_gal, dy_c * dy_c) / w_sum)
        mu_xy = float(np.dot(w_gal, dx_c * dy_c) / w_sum)
        tr = mu_xx + mu_yy
        det_term = float(np.sqrt(max((mu_xx - mu_yy) ** 2 + 4.0 * mu_xy * mu_xy, 0.0)))
        lam1 = max(0.5 * (tr + det_term), 1e-4)
        lam2 = max(0.5 * (tr - det_term), 1e-4)
        axis_ratio = float(np.sqrt(lam2 / lam1))
        eccentricity = float(np.sqrt(max(1.0 - lam2 / lam1, 0.0)))
        log_semi_major = float(np.log1p(np.sqrt(lam1)))
        centroid_offset = float(np.sqrt(mx * mx + my * my))
        r4_mean = float(np.dot(w_gal, r2_c * r2_c) / w_sum)
        r2_mean = max(m_tot / w_sum, 1e-4)
        radial_kurt = float(np.log1p(r4_mean / (r2_mean * r2_mean)))
    else:
        m20 = -1.5
        axis_ratio, eccentricity, log_semi_major, centroid_offset, radial_kurt = 1.0, 0.0, 2.0, 0.0, 1.0

    # 6. Radial surface brightness profile in 6 concentric annuli (6 dims)
    ann_vals = [float(np.log1p(lum[mask].mean() / sky_mad)) for mask in _ANNULI_MASKS]

    # 7. Azimuthal Fourier modes m=1, 2, 3, 4 in mid-ring (4 dims)
    ring_f = lum[_MID_RING].astype(np.float64)
    ring_sum = float(ring_f.sum()) + 1e-5
    fourier_modes = []
    for cm, sm in zip(_COS_M, _SIN_M):
        re_v = float(np.dot(ring_f, cm))
        im_v = float(np.dot(ring_f, sm))
        fourier_modes.append(float(np.hypot(re_v, im_v) / ring_sum))

    # 8. Outer-annulus bright clump / companion fraction (1 dim)
    clump_frac = float(np.mean(lum[_CLUMP_RING] > (5.0 * sky_mad)))

    feats = np.array(
        [
            sky_r,
            sky_g,
            sky_b,
            sky_mad,
            peak_snr,
            log_tot_r,
            log_tot_g,
            log_tot_b,
            core_rg,
            core_gb,
            core_rb,
            out_rg,
            out_gb,
            out_rb,
            color_grad_rb,
            r20,
            r50,
            r80,
            conc,
            asym180,
            asym90,
            smoothness,
            gini_val,
            m20,
            axis_ratio,
            eccentricity,
            log_semi_major,
            centroid_offset,
            radial_kurt,
            *ann_vals,
            *fourier_modes,
            clump_frac,
        ],
        dtype=np.float32,
    )
    # Replace any pathological numerical value cleanly
    feats = np.nan_to_num(feats, nan=0.0, posinf=10.0, neginf=-10.0)
    assert feats.shape == (ASTRO_DIM,), f"Expected {ASTRO_DIM} astro features, got {feats.shape}"
    return feats


def extract_astro_batch(images_rgb: np.ndarray, num_threads: int = 8) -> np.ndarray:
    """Extract 40-D astro descriptors independently for every image in an (N, H, W, 3) array."""
    n = len(images_rgb)
    if n <= 32 or num_threads <= 1:
        return np.stack([extract_astro_single(images_rgb[i]) for i in range(n)], axis=0)
    with ThreadPoolExecutor(max_workers=num_threads) as ex:
        rows = list(ex.map(extract_astro_single, (images_rgb[i] for i in range(n))))
    return np.stack(rows, axis=0).astype(np.float32)


def _yeo_johnson_apply(x: np.ndarray, lambdas: np.ndarray) -> np.ndarray:
    """Exact pure-NumPy Yeo-Johnson power transform (zero sklearn/pickle dependency at inference)."""
    x64 = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x64)
    eps = 1e-6
    for j in range(x64.shape[1]):
        col = x64[:, j]
        lmb = float(lambdas[j])
        pos = col >= 0.0
        neg = ~pos
        if np.any(pos):
            xp = col[pos]
            if abs(lmb) < eps:
                out[pos, j] = np.log1p(xp)
            else:
                out[pos, j] = (np.power(xp + 1.0, lmb) - 1.0) / lmb
        if np.any(neg):
            xn = col[neg]
            if abs(lmb - 2.0) < eps:
                out[neg, j] = -np.log1p(-xn)
            else:
                out[neg, j] = -(np.power(-xn + 1.0, 2.0 - lmb) - 1.0) / (2.0 - lmb)
    return out


@dataclass
class AstroFeatureScaler:
    """Strictly inductive Yeo-Johnson + standardization scaler serializable as plain safetensors."""

    lambdas: np.ndarray
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, train_astro: np.ndarray) -> "AstroFeatureScaler":
        x = np.asarray(train_astro, dtype=np.float64)
        pt = PowerTransformer(method="yeo-johnson", standardize=True)
        pt.fit(x)
        lambdas = np.asarray(pt.lambdas_, dtype=np.float64)
        xt = _yeo_johnson_apply(x, lambdas)
        mean = xt.mean(axis=0)
        scale = np.maximum(xt.std(axis=0), 1e-6)
        return cls(
            lambdas=lambdas.astype(np.float32),
            mean=mean.astype(np.float32),
            scale=scale.astype(np.float32),
        )

    def transform(self, astro: np.ndarray) -> np.ndarray:
        xt = _yeo_johnson_apply(astro, self.lambdas.astype(np.float64))
        z = (xt - self.mean.astype(np.float64)[None, :]) / np.maximum(self.scale.astype(np.float64)[None, :], 1e-6)
        return np.clip(np.nan_to_num(z, nan=0.0, posinf=15.0, neginf=-15.0), -15.0, 15.0).astype(np.float32)

    def to_tensors(self) -> dict[str, np.ndarray]:
        return {
            "astro_lambdas": self.lambdas.astype(np.float32),
            "astro_mean": self.mean.astype(np.float32),
            "astro_scale": self.scale.astype(np.float32),
        }

    @classmethod
    def from_tensors(cls, data: dict[str, np.ndarray]) -> "AstroFeatureScaler":
        return cls(
            lambdas=np.asarray(data["astro_lambdas"], dtype=np.float32),
            mean=np.asarray(data["astro_mean"], dtype=np.float32),
            scale=np.asarray(data["astro_scale"], dtype=np.float32),
        )
