"""Small, per-image scoring changes and paired training-derived evaluation."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge

from config import CLASS_TO_IDX, KNOWN_CLASSES
from ood_scoring import smoothed_val_quantile

FUSION = "S_dual_lite"
VARIANTS = ("v6", "quality", "morphology", "ftd_025", "ftd_075")
PROBE_VARIANT = "probe_head"
SPIRALS = (CLASS_TO_IDX["naos"], CLASS_TO_IDX["vega"])
QUALITY = {"sky_noise": 3, "peak_snr": 4, "half_light_radius": 16, "axis_ratio": 24, "centroid_offset": 27}
MORPHOLOGY = (47, 57, 58, 62)
UNKNOWN = len(KNOWN_CLASSES)
PRIORS = (0.297, 0.302)
FAMILIES = ("attenuation", "phase")
PROBE_KINDS = tuple(f"{family}_{kind}" for family in FAMILIES for kind in ("edit", "sham"))


def quality_features(astro: np.ndarray) -> np.ndarray:
    features = astro[:, list(QUALITY.values())].astype(np.float64)
    features[:, 0] = np.log(np.maximum(features[:, 0], 1e-6))
    return features


def robust_scale(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    low, middle, high = np.quantile(values, (0.25, 0.5, 0.75), axis=0)
    return middle, np.maximum(high - low, 1e-6)


@dataclass
class Adjustments:
    tensors: dict[str, np.ndarray]

    @classmethod
    def fit(cls, astro: np.ndarray, labels: np.ndarray, train_scores: np.ndarray) -> Adjustments:
        center, scale = robust_scale(quality_features(astro))
        quality = np.clip((quality_features(astro) - center) / scale, -5.0, 5.0)
        ridge = Ridge(alpha=10.0).fit(quality, train_scores)
        tensors = {
            "quality_center": center, "quality_scale": scale,
            "quality_coef": ridge.coef_, "quality_offset": np.array(ridge.intercept_ - np.median(ridge.predict(quality))),
        }
        distance = []
        for c in SPIRALS:
            selected = labels == c
            x = quality[selected]
            features = astro[selected][:, MORPHOLOGY].astype(np.float64)
            ridge = Ridge(alpha=10.0).fit(x, features)
            residual = features - ridge.predict(x)
            median, spread = robust_scale(residual)
            tensors.update({
                f"morphology_{c}_coef": ridge.coef_, f"morphology_{c}_intercept": ridge.intercept_,
                f"morphology_{c}_center": median, f"morphology_{c}_scale": spread,
            })
            distance.append(np.sqrt(np.mean(((residual - median) / spread) ** 2, axis=1)))
        tensors["morphology_center"], tensors["morphology_scale"] = robust_scale(np.concatenate(distance))
        return cls(tensors)

    def fit_probe_head(self, clean: np.ndarray, sham: np.ndarray, edited: np.ndarray) -> None:
        # Fit only on attenuation from the 8,500-row fit pool. Phase disruption
        # stays unseen until development and tests whether the head transfers.
        columns = (*QUALITY.values(), *MORPHOLOGY, 61, 64, 65, 77, 78)
        center, scale = robust_scale(clean[:, columns].astype(np.float64))
        inputs = [(a[:, columns].astype(np.float64) - center) / scale for a in (clean, sham, edited)]
        labels = np.repeat((0, 0, 1), [len(a) for a in inputs])
        clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=500)
        clf.fit(np.clip(np.concatenate(inputs), -5, 5), labels)
        known_logit = clf.decision_function(np.clip(inputs[0], -5, 5))
        mid, spread = robust_scale(known_logit)
        self.tensors.update({
            "probe_head_columns": np.array(columns, dtype=np.int64),
            "probe_head_center": center, "probe_head_scale": scale,
            "probe_head_coef": clf.coef_[0], "probe_head_intercept": clf.intercept_[0] - mid,
            "probe_head_logit_scale": spread,
        })

    def apply(self, variant: str, astro: np.ndarray, preds: np.ndarray, baseline: np.ndarray) -> np.ndarray:
        if variant == PROBE_VARIANT:
            t = self.tensors
            features = (astro[:, t["probe_head_columns"]] - t["probe_head_center"]) / t["probe_head_scale"]
            logits = np.clip(features, -5, 5) @ t["probe_head_coef"] + t["probe_head_intercept"]
            correction = np.clip(logits / t["probe_head_logit_scale"], -4.0, 6.0)
            return baseline + 0.15 * np.where(np.isin(preds, SPIRALS), correction, 0.0)
        if variant not in ("quality", "morphology"):
            return baseline

        t = self.tensors
        quality = np.clip((quality_features(astro) - t["quality_center"]) / t["quality_scale"], -5.0, 5.0)
        if variant == "quality":
            return baseline - 0.5 * (quality @ t["quality_coef"] + t["quality_offset"])

        scores = baseline.copy()
        for c in SPIRALS:
            selected = preds == c
            prefix = f"morphology_{c}"
            expected = quality[selected] @ t[f"{prefix}_coef"].T + t[f"{prefix}_intercept"]
            residual = astro[selected][:, MORPHOLOGY] - expected
            z = (residual - t[f"{prefix}_center"]) / t[f"{prefix}_scale"]
            distance = np.sqrt(np.mean(z ** 2, axis=1))
            morphology = np.clip((distance - t["morphology_center"]) / t["morphology_scale"], -4.0, 6.0)
            scores[selected] = 0.9 * scores[selected] + 0.1 * morphology
        return scores


def threshold(scores: np.ndarray, q: float = 0.92) -> float:
    return smoothed_val_quantile(scores, q)


def predict_labels(preds: np.ndarray, scores: np.ndarray, tau: float) -> np.ndarray:
    return np.where(scores > tau, UNKNOWN, preds)


@dataclass
class Predictions:
    clean: np.ndarray
    probes: dict[str, np.ndarray]


def clean_metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    return {
        "false_rejection": float(np.mean(pred == UNKNOWN)),
        "retained_correct_recall": float(np.mean(y == pred)),
    }


def proxy_metrics(y: np.ndarray, clean: np.ndarray, edited: np.ndarray, prior: float) -> dict[str, float]:
    n = UNKNOWN + 1
    counts = np.bincount(n * y + clean, minlength=n * n).reshape(n, n).astype(float)
    counts *= (1.0 - prior) / len(y)
    counts[UNKNOWN] = np.bincount(edited, minlength=n) * (prior / len(edited))
    f1 = 2.0 * counts.diagonal() / np.maximum(counts.sum(axis=0) + counts.sum(axis=1), 1e-12)
    return {
        "U": float(f1[UNKNOWN]), "K": float(f1[:UNKNOWN].mean()),
        "proxy_uk": float(f1[UNKNOWN] * f1[:UNKNOWN].mean()),
        "probe_recall": float(np.mean(edited == UNKNOWN)),
        **clean_metrics(y, clean),
    }


def proxy_gain(y: np.ndarray, base: Predictions, candidate: Predictions, family: str) -> float:
    key = f"{family}_edit"
    before = proxy_metrics(y, base.clean, base.probes[key], PRIORS[0])
    after = proxy_metrics(y, candidate.clean, candidate.probes[key], PRIORS[0])
    return after["proxy_uk"] - before["proxy_uk"]


def promotion_gate(
    y: np.ndarray, sources: np.ndarray, baseline: Predictions, candidate: Predictions,
    repeats: int = 1000,
) -> dict:
    # Preserve the clean/probe pairing and class counts as source groups are resampled.
    probe_index = np.full(len(y), -1, dtype=int)
    probe_index[sources] = np.arange(len(sources))
    strata = [
        np.flatnonzero((y == c) & ((probe_index >= 0) == has_probe))
        for c in range(UNKNOWN) for has_probe in (False, True)
    ]
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(repeats):
        clean = np.concatenate([rng.choice(group, size=len(group), replace=True) for group in strata if len(group)])
        probes = probe_index[clean]
        probes = probes[probes >= 0]
        resampled = [
            Predictions(p.clean[clean], {f"{f}_edit": p.probes[f"{f}_edit"][probes] for f in FAMILIES})
            for p in (baseline, candidate)
        ]
        draws.append(np.mean([proxy_gain(y[clean], *resampled, family) for family in FAMILIES]))

    gains = {family: proxy_gain(y, baseline, candidate, family) for family in FAMILIES}
    ci = np.quantile(draws, (0.025, 0.975)).tolist()
    recall_delta = {
        KNOWN_CLASSES[c]: clean_metrics(y[y == c], candidate.clean[y == c])["retained_correct_recall"]
        - clean_metrics(y[y == c], baseline.clean[y == c])["retained_correct_recall"]
        for c in SPIRALS
    }
    sham_delta = {
        family: float(np.mean(candidate.probes[f"{family}_sham"] == UNKNOWN) -
                      np.mean(baseline.probes[f"{family}_sham"] == UNKNOWN))
        for family in FAMILIES
    }
    checks = {
        "both_probes_gain": min(gains.values()) >= 0.005,
        "paired_ci_positive": ci[0] > 0,
        "spiral_recall": min(recall_delta.values()) >= -0.02 - 1e-12,
        "sham_rejection": max(sham_delta.values()) <= 0.02 + 1e-12,
    }
    return {
        "passed": all(checks.values()), "checks": checks, "proxy_gains": gains,
        "paired_ci95": ci, "spiral_recall_delta": recall_delta, "sham_rejection_delta": sham_delta,
    }


def choose_challenger(y: np.ndarray, results: dict[str, Predictions], elements: dict[str, int]) -> str:
    variants = tuple(name for name in results if name != "v6")
    return max(variants, key=lambda name: (
        round(min(proxy_gain(y, results["v6"], results[name], family) for family in FAMILIES), 12),
        -elements[name], -variants.index(name),
    ))


_y, _x = np.mgrid[:256, :256].astype(np.float32) - 127.5
_radius = np.hypot(_x, _y)
_theta = np.arctan2(_y, _x)
_ring = _radius.astype(int)
_taper = np.clip((_radius - 24) / 8, 0, 1) * np.clip((88 - _radius) / 12, 0, 1)
_taper = (0.5 - 0.5 * np.cos(np.pi * _taper))[..., None]


def make_probes(image: np.ndarray, image_id: str) -> dict[str, np.ndarray]:
    """Apply two controlled annular perturbations and corresponding sham edits."""
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(image_id.encode()).digest()[:8], "little"))
    image = image.astype(np.float32)
    smooth = cv2.GaussianBlur(image, (0, 0), 2.0, borderType=cv2.BORDER_REFLECT_101)
    fine = image - smooth
    counts = np.bincount(_ring.ravel())
    curve = np.stack([
        np.bincount(_ring.ravel(), weights=smooth[..., c].ravel()) / np.maximum(counts, 1)
        for c in range(3)
    ], axis=-1)
    radial = curve[_ring]
    coherent = smooth - radial
    angle = float(rng.choice((-1, 1)) * rng.uniform(0.20, 0.35))

    def rotated(offset: np.ndarray | float) -> np.ndarray:
        angle_map = _theta + offset
        x = (_radius * np.cos(angle_map) + 127.5).astype(np.float32)
        y = (_radius * np.sin(angle_map) + 127.5).astype(np.float32)
        return cv2.remap(coherent, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    def mix(replacement: np.ndarray) -> np.ndarray:
        return np.clip(np.rint(image + _taper * (replacement - smooth)), 0, 255).astype(np.uint8)

    drift = angle + np.sign(angle) * 1.1 * np.sin((_radius - 32.0) * np.pi / 25.0)
    # Keep the original high frequencies, core and sky while changing outer coherence.
    return {
        "attenuation_edit": mix(radial + 0.35 * rotated(angle)),
        "attenuation_sham": mix(radial + rotated(angle)),
        "phase_edit": mix(radial + rotated(drift)),
        "phase_sham": mix(radial + rotated(angle)),
    }
