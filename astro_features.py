"""Deterministic 88-D per-image classical astrophysical descriptor extractor + Yeo-Johnson scaler.

Strictly per-image inductive: computes 40 original + 48 SDSS morphological descriptors
(2D log-spiral Fourier & chirality, radial m=2 phase twist, outer-disk azimuthal roughness &
high-pass blue/red texture, bar/mid/outer photometry, minor-axis dust-lane reddening,
a4 diskiness, S-warp, and secondary-nucleus detector) from a single 256x256x3 uint8 RGB image.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math

import cv2
import numpy as np
from sklearn.preprocessing import PowerTransformer

ASTRO_DIM: int = 88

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

# --- Precomputed grids for dims 40..87 (48 new SDSS descriptors) ---
# 1. 2D Log-Spiral Fourier Transform (r in [16, 72], m=2, p in {-8,-5,-3,0,+3,+5,+8})
_SPIRAL_MASK = (_RR >= 16.0) & (_RR <= 72.0)
_SPIRAL_TH = _THETA[_SPIRAL_MASK].astype(np.float64)
_SPIRAL_LNR = np.log(np.maximum(_RR[_SPIRAL_MASK].astype(np.float64), 1.0))
_SPIRAL_PS: tuple[int, ...] = (-8, -5, -3, 0, 3, 5, 8)
_SPIRAL_COS = {p: np.cos(2.0 * _SPIRAL_TH + float(p) * _SPIRAL_LNR) for p in _SPIRAL_PS}
_SPIRAL_SIN = {p: np.sin(2.0 * _SPIRAL_TH + float(p) * _SPIRAL_LNR) for p in _SPIRAL_PS}

# 2. Radial m=2 phase twist rings: [10,26], [26,52], [52,82]
_TWIST_RINGS = [(_RR >= 10.0) & (_RR < 26.0), (_RR >= 26.0) & (_RR < 52.0), (_RR >= 52.0) & (_RR <= 82.0)]
_TWIST_COS2 = [np.cos(2.0 * _THETA[m].astype(np.float64)) for m in _TWIST_RINGS]
_TWIST_SIN2 = [np.sin(2.0 * _THETA[m].astype(np.float64)) for m in _TWIST_RINGS]

# 3. Outer-disk azimuthal roughness radial bins (6 bins spanning [16, 76])
_AZ_BINS = [(_RR >= float(r0)) & (_RR < float(r0 + 10)) for r0 in range(16, 76, 10)]

# 4. Bar / mid-disk / outer-ring photometry masks
_BAR_MASK = (_RR >= 8.0) & (_RR < 24.0)
_MID_DISK_MASK = (_RR >= 24.0) & (_RR < 56.0)
_OUT_RING_MASK = (_RR >= 56.0) & (_RR <= 86.0)

# 5. Dust lane / a4 diskiness / S-warp / secondary nucleus masks
_A4_MASK = (_RR >= 10.0) & (_RR <= 65.0)
_A4_TH = _THETA[_A4_MASK].astype(np.float64)
_OUT_ODD_MASK = (_RR >= 42.0) & (_RR <= 86.0)
_OUT_ODD_COS1 = np.cos(_THETA[_OUT_ODD_MASK].astype(np.float64))
_OUT_ODD_SIN1 = np.sin(_THETA[_OUT_ODD_MASK].astype(np.float64))
_OUT_ODD_COS3 = np.cos(3.0 * _THETA[_OUT_ODD_MASK].astype(np.float64))
_OUT_ODD_SIN3 = np.sin(3.0 * _THETA[_OUT_ODD_MASK].astype(np.float64))
_OUT_ODD_DX = _DX[_OUT_ODD_MASK].astype(np.float64)
_OUT_ODD_DY = _DY[_OUT_ODD_MASK].astype(np.float64)
_DUST_BOX_MASK = _RR <= 40.0
_DUST_DX = _DX[_DUST_BOX_MASK].astype(np.float64)
_DUST_DY = _DY[_DUST_BOX_MASK].astype(np.float64)
_PRIM_SEARCH_MASK = _RR <= 24.0
_SEC_SEARCH_MASK = _RR <= 90.0


def _gini(values: np.ndarray) -> float:
    v = np.sort(np.abs(values.astype(np.float64)))
    n = len(v)
    s = float(v.sum())
    if n < 2 or s <= 1e-12:
        return 0.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float(np.sum((2.0 * idx - n - 1.0) * v) / (n * s))


def _wrap_angle_pi2(delta: float) -> float:
    """Wrap m=2 orientation angle difference into [0, pi/2]."""
    d = abs(delta) % math.pi
    return float(min(d, math.pi - d))


def extract_astro_single(image_rgb: np.ndarray) -> np.ndarray:
    """Extract 88 deterministic, rotation-invariant classical astrophysical features from one RGB uint8 image."""
    if image_rgb.shape[:2] != (_H, _W):
        image_rgb = cv2.resize(image_rgb, (_W, _H), interpolation=cv2.INTER_LINEAR)
    x = image_rgb.astype(np.float32) * (1.0 / 255.0)
    r_ch, g_ch, b_ch = x[..., 0], x[..., 1], x[..., 2]

    # 1. Sky background estimation & SNR (5 dims)
    sky_r = float(np.median(r_ch[_BORDER_MASK]))
    sky_g = float(np.median(g_ch[_BORDER_MASK]))
    sky_b = float(np.median(b_ch[_BORDER_MASK]))

    rs = np.maximum(r_ch - sky_r, 0.0)
    gs = np.maximum(g_ch - sky_g, 0.0)
    bs = np.maximum(b_ch - sky_b, 0.0)
    lum = (rs + gs + bs) * (1.0 / 3.0)

    border_lum = (r_ch[_BORDER_MASK] + g_ch[_BORDER_MASK] + b_ch[_BORDER_MASK]) * (1.0 / 3.0)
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

    # 5. Gini & M20 + 2nd-order moments (7 dims)
    seg_r = float(np.clip(1.5 * r80, 20.0, 88.0))
    gini_val = _gini(lum[_RR <= seg_r])

    w_gal = lum_gal.astype(np.float64)
    w_sum = float(w_gal.sum())
    if w_sum > 1e-6:
        mx = float(np.dot(w_gal, _DX_GAL) / w_sum)
        my = float(np.dot(w_gal, _DY_GAL) / w_sum)
        dx_c = _DX_GAL - mx
        dy_c = _DY_GAL - my
        r2_c = dx_c * dx_c + dy_c * dy_c
        m_tot = float(np.dot(w_gal, r2_c))
        order_b = np.argsort(w_gal)[::-1]
        c_b_flux = np.cumsum(w_gal[order_b])
        k20 = max(1, int(np.searchsorted(c_b_flux, 0.20 * w_sum)) + 1)
        idx20 = order_b[:k20]
        m20_num = float(np.dot(w_gal[idx20], r2_c[idx20]))
        m20 = float(np.log10(max(m20_num, 1e-6) / max(m_tot, 1e-6)))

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
        th_maj = 0.5 * math.atan2(2.0 * mu_xy, mu_xx - mu_yy)
    else:
        m20 = -1.5
        axis_ratio, eccentricity, log_semi_major, centroid_offset, radial_kurt = 1.0, 0.0, 2.0, 0.0, 1.0
        th_maj = 0.0

    # 6. Radial surface brightness profile in 6 concentric annuli (6 dims)
    ann_vals = [float(np.log1p(lum[mask].mean() / sky_mad)) for mask in _ANNULI_MASKS]

    # 7. Azimuthal Fourier modes m=1, 2, 3, 4 in mid-ring (4 dims)
    ring_f = lum[_MID_RING].astype(np.float64)
    ring_sum = float(ring_f.sum()) + 1e-5
    fourier_modes = [float(math.hypot(float(np.dot(ring_f, cm)), float(np.dot(ring_f, sm))) / ring_sum) for cm, sm in zip(_COS_M, _SIN_M)]

    # 8. Outer-annulus bright clump / companion fraction (1 dim)
    clump_frac = float(np.mean(lum[_CLUMP_RING] > (5.0 * sky_mad)))

    # =========================================================================
    # NEW 48 SDSS DESCRIPTORS (dims 40..87)
    # =========================================================================

    # 9. 2D Log-Spiral Fourier Transform & Chirality (14 dims)
    sp_l = lum[_SPIRAL_MASK].astype(np.float64)
    sp_b = bs[_SPIRAL_MASK].astype(np.float64)
    sum_sp_l = float(sp_l.sum()) + 1e-5
    sum_sp_b = float(sp_b.sum()) + 1e-5

    amp_l = {p: math.hypot(float(np.dot(sp_l, _SPIRAL_COS[p])), float(np.dot(sp_l, _SPIRAL_SIN[p]))) / sum_sp_l for p in _SPIRAL_PS}
    amp_b = {p: math.hypot(float(np.dot(sp_b, _SPIRAL_COS[p])), float(np.dot(sp_b, _SPIRAL_SIN[p]))) / sum_sp_b for p in _SPIRAL_PS}

    al_0 = amp_l[0]
    al_3 = 0.5 * (amp_l[3] + amp_l[-3])
    al_5 = 0.5 * (amp_l[5] + amp_l[-5])
    al_8 = 0.5 * (amp_l[8] + amp_l[-8])
    chir_l3 = abs(amp_l[3] - amp_l[-3]) / (amp_l[3] + amp_l[-3] + 1e-5)
    chir_l5 = abs(amp_l[5] - amp_l[-5]) / (amp_l[5] + amp_l[-5] + 1e-5)
    chir_l8 = abs(amp_l[8] - amp_l[-8]) / (amp_l[8] + amp_l[-8] + 1e-5)

    chiral_ratio_l = max(amp_l[-8], amp_l[-5], amp_l[-3], amp_l[3], amp_l[5], amp_l[8]) / (al_0 + 1e-4)
    chiral_ratio_b = max(amp_b[-8], amp_b[-5], amp_b[-3], amp_b[3], amp_b[5], amp_b[8]) / (amp_b[0] + 1e-4)
    ab_3 = 0.5 * (amp_b[3] + amp_b[-3])
    ab_5 = 0.5 * (amp_b[5] + amp_b[-5])
    chir_b3 = abs(amp_b[3] - amp_b[-3]) / (amp_b[3] + amp_b[-3] + 1e-5)
    chir_b5 = abs(amp_b[5] - amp_b[-5]) / (amp_b[5] + amp_b[-5] + 1e-5)
    chir_b8 = abs(amp_b[8] - amp_b[-8]) / (amp_b[8] + amp_b[-8] + 1e-5)

    # 10. Radial m=2 Phase Twist & Multi-Ring Harmonics (8 dims)
    a2_rings = []
    phi2_rings = []
    for mask, c2, s2 in zip(_TWIST_RINGS, _TWIST_COS2, _TWIST_SIN2):
        rf = lum[mask].astype(np.float64)
        rs_sum = float(rf.sum()) + 1e-5
        re_v = float(np.dot(rf, c2))
        im_v = float(np.dot(rf, s2))
        a2_rings.append(math.hypot(re_v, im_v) / rs_sum)
        phi2_rings.append(0.5 * math.atan2(im_v, re_v))
    twist_in_mid = _wrap_angle_pi2(phi2_rings[1] - phi2_rings[0])
    twist_mid_out = _wrap_angle_pi2(phi2_rings[2] - phi2_rings[1])
    twist_in_out = _wrap_angle_pi2(phi2_rings[2] - phi2_rings[0])
    a2_ratio_mid_in = math.log((a2_rings[1] + 1e-4) / (a2_rings[0] + 1e-4))
    a2_ratio_out_mid = math.log((a2_rings[2] + 1e-4) / (a2_rings[1] + 1e-4))

    # 11. Outer-Disk Azimuthal Roughness & Blue/Red High-Pass Texture (10 dims)
    def _az_rough(img_ch: np.ndarray) -> tuple[float, float, float]:
        vals = []
        for m in _AZ_BINS:
            v = img_ch[m].astype(np.float64)
            med = float(np.median(v))
            mean_v = float(v.mean()) + 1e-4
            vals.append(float(np.sqrt(np.mean((v - med) ** 2))) / mean_v)
        return float(np.mean(vals)), float(np.mean(vals[:3])), float(np.mean(vals[3:]))

    az_rough_l, az_in_l, az_out_l = _az_rough(lum)
    az_rough_r, _, _ = _az_rough(rs)
    az_rough_b, _, _ = _az_rough(bs)
    az_rough_grad = az_out_l - az_in_l
    az_rough_b_over_r = math.log((az_rough_b + 1e-4) / (az_rough_r + 1e-4))

    def _hp_energy(img_ch: np.ndarray) -> float:
        blur = cv2.GaussianBlur(img_ch, (7, 7), sigmaX=2.0)
        diff = np.abs(img_ch[_SPIRAL_MASK] - blur[_SPIRAL_MASK])
        return float(diff.sum()) / (float(img_ch[_SPIRAL_MASK].sum()) + 1e-4)

    hp_l = _hp_energy(lum)
    hp_r = _hp_energy(rs)
    hp_g = _hp_energy(gs)
    hp_b = _hp_energy(bs)
    hp_b_over_r = math.log((hp_b + 1e-4) / (hp_r + 1e-4))

    # 12. Bar / Mid-Disk / Outer-Ring Photometry (6 dims)
    bar_r = float(rs[_BAR_MASK].mean()) + eps
    bar_g = float(gs[_BAR_MASK].mean()) + eps
    bar_b = float(bs[_BAR_MASK].mean()) + eps
    mid_r = float(rs[_MID_DISK_MASK].mean()) + eps
    mid_g = float(gs[_MID_DISK_MASK].mean()) + eps
    mid_b = float(bs[_MID_DISK_MASK].mean()) + eps
    out_r2 = float(rs[_OUT_RING_MASK].mean()) + eps
    out_b2 = float(bs[_OUT_RING_MASK].mean()) + eps

    bar_rb = math.log(bar_r / bar_b)
    bar_gb = math.log(bar_g / bar_b)
    mid_rb = math.log(mid_r / mid_b)
    mid_gb = math.log(mid_g / mid_b)
    outer_rb = math.log(out_r2 / out_b2)
    bar_vs_mid_rb = bar_rb - mid_rb

    # 13. Minor-Axis Dust-Lane Reddening, a4 Diskiness, S-Warp & Secondary-Nucleus Detector (10 dims)
    ct, st = math.cos(th_maj), math.sin(th_maj)
    u_maj = _DUST_DX * ct + _DUST_DY * st
    v_min = -_DUST_DX * st + _DUST_DY * ct
    abs_u = np.abs(u_maj)
    abs_v = np.abs(v_min)
    m_core_strip = (abs_u <= 28.0) & (abs_v <= 4.0)
    m_wing_strip = (abs_u <= 28.0) & (abs_v >= 6.0) & (abs_v <= 16.0)

    lum_db = lum[_DUST_BOX_MASK]
    rs_db = rs[_DUST_BOX_MASK]
    bs_db = bs[_DUST_BOX_MASK]
    cl_m = float(lum_db[m_core_strip].mean()) + eps
    wl_m = float(lum_db[m_wing_strip].mean()) + eps
    cb_m = float(bs_db[m_core_strip].mean()) + eps
    wb_m = float(bs_db[m_wing_strip].mean()) + eps
    cr_m = float(rs_db[m_core_strip].mean()) + eps
    wr_m = float(rs_db[m_wing_strip].mean()) + eps

    minor_trough_depth = math.log(wl_m / cl_m)
    minor_trough_b = math.log(wb_m / cb_m)
    minor_reddening = math.log(cr_m / cb_m) - math.log(wr_m / wb_m)

    # Aligned a4 diskiness & b4 skew
    a4_f = lum[_A4_MASK].astype(np.float64)
    a4_sum = float(a4_f.sum()) + 1e-5
    rel4 = 4.0 * (_A4_TH - th_maj)
    a4_disky = float(np.dot(a4_f, np.cos(rel4)) / a4_sum)
    b4_skew = abs(float(np.dot(a4_f, np.sin(rel4)) / a4_sum))

    # Outer odd harmonics (m=1, 3) & S-warp in [42, 86]
    odd_f = lum[_OUT_ODD_MASK].astype(np.float64)
    odd_sum = float(odd_f.sum()) + 1e-5
    outer_m1 = math.hypot(float(np.dot(odd_f, _OUT_ODD_COS1)), float(np.dot(odd_f, _OUT_ODD_SIN1))) / odd_sum
    outer_m3 = math.hypot(float(np.dot(odd_f, _OUT_ODD_COS3)), float(np.dot(odd_f, _OUT_ODD_SIN3))) / odd_sum
    u_odd = _OUT_ODD_DX * ct + _OUT_ODD_DY * st
    v_odd = -_OUT_ODD_DX * st + _OUT_ODD_DY * ct
    s_warp = abs(float(np.dot(odd_f, np.sign(u_odd) * v_odd) / (odd_sum * 64.0)))

    # Secondary-nucleus detector (mask r <= 10px around primary peak inside r <= 24)
    lum_s = cv2.GaussianBlur(lum, (5, 5), sigmaX=1.0)
    prim_vals = np.where(_PRIM_SEARCH_MASK, lum_s, -1.0)
    p_flat = int(np.argmax(prim_vals))
    py, px = divmod(p_flat, _W)
    prim_val = float(lum_s[py, px]) + 1e-4
    dist2_prim = (_YY - float(py)) ** 2 + (_XX - float(px)) ** 2
    sec_mask = _SEC_SEARCH_MASK & (dist2_prim > 100.0)
    sec_vals = np.where(sec_mask, lum_s, -1.0)
    s_flat = int(np.argmax(sec_vals))
    sy, sx = divmod(s_flat, _W)
    sec_val = max(float(lum_s[sy, sx]), 0.0)
    sec_peak_ratio = sec_val / prim_val
    sec_peak_radius = math.hypot(float(sy - py), float(sx - px)) / 90.0

    feats = np.array(
        [
            # Original 40 dims (0..39 — UNCHANGED!)
            sky_r, sky_g, sky_b, sky_mad, peak_snr,
            log_tot_r, log_tot_g, log_tot_b,
            core_rg, core_gb, core_rb, out_rg, out_gb, out_rb, color_grad_rb,
            r20, r50, r80, conc,
            asym180, asym90, smoothness,
            gini_val, m20,
            axis_ratio, eccentricity, log_semi_major, centroid_offset, radial_kurt,
            *ann_vals,
            *fourier_modes,
            clump_frac,
            # New 48 dims (40..87)
            # Log-spiral Fourier & chirality (14)
            al_0, al_3, al_5, al_8, chir_l3, chir_l5, chir_l8,
            chiral_ratio_l, chiral_ratio_b, ab_3, ab_5, chir_b3, chir_b5, chir_b8,
            # Radial m=2 phase twist & ring harmonics (8)
            a2_rings[0], a2_rings[1], a2_rings[2],
            twist_in_mid, twist_mid_out, twist_in_out,
            a2_ratio_mid_in, a2_ratio_out_mid,
            # Outer-disk azimuthal roughness & blue/red high-pass texture (10)
            az_rough_l, az_rough_r, az_rough_b, az_rough_grad, az_rough_b_over_r,
            hp_l, hp_r, hp_g, hp_b, hp_b_over_r,
            # Bar / mid-disk / outer-ring photometry (6)
            bar_rb, bar_gb, mid_rb, mid_gb, outer_rb, bar_vs_mid_rb,
            # Dust lane, a4 diskiness, S-warp & secondary nucleus (10)
            minor_trough_depth, minor_trough_b, minor_reddening,
            a4_disky, b4_skew, outer_m1, outer_m3, s_warp,
            sec_peak_ratio, sec_peak_radius,
        ],
        dtype=np.float32,
    )
    feats = np.nan_to_num(feats, nan=0.0, posinf=10.0, neginf=-10.0)
    assert feats.shape == (ASTRO_DIM,), f"Expected {ASTRO_DIM} astro features, got {feats.shape}"
    return feats


def extract_astro_batch(images_rgb: np.ndarray, num_threads: int = 8) -> np.ndarray:
    """Extract 88-D astro descriptors independently for every image in an (N, H, W, 3) array."""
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
