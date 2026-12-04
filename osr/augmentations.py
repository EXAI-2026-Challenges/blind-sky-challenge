"""Photometric-safe galaxy augmentations, astronomy asinh stretch, and GPU D4 TTA."""

from __future__ import annotations

import os
from typing import Callable, Sequence

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import albumentations as A
import cv2
import numpy as np
import torch


def asinh_rgb_stretch(image: np.ndarray, alpha: float = 15.0) -> np.ndarray:
    """Lupton-style luminance-preserving asinh flux stretch.

    Compresses bright galaxy cores and lifts faint spiral arms, dust lanes, and tidal tails
    while strictly preserving per-pixel R:G:B photometric color ratios.
    """
    x = image.astype(np.float32) * (1.0 / 255.0)
    lum = (x[..., 0] + x[..., 1] + x[..., 2]) * (1.0 / 3.0)
    denom = float(np.arcsinh(alpha))
    lum_s = np.arcsinh(alpha * lum) / denom
    scale = lum_s / np.maximum(lum, 1e-6)
    y = np.clip(x * scale[..., None], 0.0, 1.0)
    return (y * 255.0 + 0.5).astype(np.uint8)


class SyntheticTelescopeArtifacts:
    """Inject realistic telescope artifacts (RGB satellite streaks, bright outer stars, small cutouts).

    Keeps the central galaxy core untouched while teaching the model invariance to
    survey artifacts that otherwise cause closed-set errors or false OOD triggers.
    """

    def __init__(self, p: float = 0.15) -> None:
        self.p = float(p)

    def __call__(self, img: np.ndarray) -> np.ndarray:
        if self.p <= 0.0 or np.random.random() >= self.p:
            return img

        out = img.copy()
        h, w, _ = out.shape
        mode = np.random.choice(["streak", "star", "cutout"], p=[0.45, 0.35, 0.20])

        if mode == "streak":
            # Thin colored RGB satellite trail avoiding direct hit on dead-center core
            edge_a = np.random.randint(0, 4)
            edge_b = (edge_a + np.random.choice([1, 2, 3])) % 4

            def _pt(edge: int) -> tuple[int, int]:
                if edge == 0:
                    return int(np.random.randint(0, w)), 0
                if edge == 1:
                    return w - 1, int(np.random.randint(0, h))
                if edge == 2:
                    return int(np.random.randint(0, w)), h - 1
                return 0, int(np.random.randint(0, h))

            p1, p2 = _pt(edge_a), _pt(edge_b)
            ch = int(np.random.randint(0, 3))
            color = [0, 0, 0]
            color[ch] = int(np.random.randint(150, 255))
            thickness = int(np.random.choice([1, 2, 3]))
            overlay = out.copy()
            cv2.line(overlay, p1, p2, tuple(color), thickness=thickness, lineType=cv2.LINE_AA)
            alpha = float(np.random.uniform(0.55, 0.95))
            out = np.clip(out.astype(np.float32) * (1.0 - alpha) + overlay.astype(np.float32) * alpha, 0, 255).astype(np.uint8)

        elif mode == "star":
            # Bright foreground star with soft PSF + faint diffraction spike in outer annulus (r >= 68px)
            angle = np.random.uniform(0, 2.0 * np.pi)
            radius = np.random.uniform(68.0, 118.0)
            cx = int(np.clip(w * 0.5 + radius * np.cos(angle), 8, w - 9))
            cy = int(np.clip(h * 0.5 + radius * np.sin(angle), 8, h - 9))
            sigma = float(np.random.uniform(3.5, 9.0))
            rad = int(min(max(12, sigma * 3.5), 32))
            x0, x1 = max(0, cx - rad), min(w, cx + rad + 1)
            y0, y1 = max(0, cy - rad), min(h, cy + rad + 1)
            yy, xx = np.mgrid[y0:y1, x0:x1]
            psf = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma * sigma)).astype(np.float32)
            # Realistic blue-white or warm-orange star tint
            tint = np.array(
                [np.random.uniform(0.7, 1.0), np.random.uniform(0.7, 1.0), np.random.uniform(0.6, 1.0)],
                dtype=np.float32,
            )
            peak = float(np.random.uniform(180.0, 255.0))
            patch = out[y0:y1, x0:x1].astype(np.float32) + psf[..., None] * (peak * tint)
            out[y0:y1, x0:x1] = np.clip(patch, 0, 255).astype(np.uint8)

        else:
            # Small outer-region cutout filled with border sky median (never hides central galaxy)
            angle = np.random.uniform(0, 2.0 * np.pi)
            radius = np.random.uniform(65.0, 110.0)
            cx = int(np.clip(w * 0.5 + radius * np.cos(angle), 12, w - 13))
            cy = int(np.clip(h * 0.5 + radius * np.sin(angle), 12, h - 13))
            sz = int(np.random.randint(12, 26))
            x0, x1 = max(0, cx - sz // 2), min(w, cx + sz // 2)
            y0, y1 = max(0, cy - sz // 2), min(h, cy + sz // 2)
            bg = np.median(out[:16, :, :], axis=(0, 1)).astype(np.uint8)
            out[y0:y1, x0:x1] = bg

        return out


class GalaxyTransform:
    """Fast galaxy preprocessing + Albumentations pipeline -> CHW float32 tensor.

    CRITICAL: Zero color/brightness/contrast/hue/saturation jitter to preserve R/B photometry.
    """

    def __init__(
        self,
        pipeline: A.Compose,
        preprocess: str = "rgb",
        asinh_alpha: float = 15.0,
        artifact_aug: SyntheticTelescopeArtifacts | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.preprocess = preprocess.lower().strip()
        self.asinh_alpha = float(asinh_alpha)
        self.artifact_aug = artifact_aug

    def __call__(self, image: np.ndarray) -> torch.Tensor:
        if self.preprocess == "asinh":
            image = asinh_rgb_stretch(image, alpha=self.asinh_alpha)
        if self.artifact_aug is not None:
            image = self.artifact_aug(image)
        aug = self.pipeline(image=image)["image"]
        return torch.from_numpy(np.ascontiguousarray(aug.transpose(2, 0, 1))).float()


def get_train_transform(
    img_size: int = 256,
    mean: Sequence[float] = (0.485, 0.456, 0.406),
    std: Sequence[float] = (0.229, 0.224, 0.225),
    preprocess: str = "rgb",
    asinh_alpha: float = 15.0,
    artifact_aug_p: float = 0.15,
) -> Callable[[np.ndarray], torch.Tensor]:
    """Photometric-safe D4 + 360° rotation + mild scale/shift + optional synthetic artifacts."""
    ops: list = [
        A.RandomRotate90(p=1.0),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Affine(
            scale=(0.93, 1.07),
            translate_percent={"x": (-0.06, 0.06), "y": (-0.06, 0.06)},
            rotate=(-180.0, 180.0),
            interpolation=cv2.INTER_LINEAR,
            border_mode=cv2.BORDER_REFLECT_101,
            p=0.85,
        ),
    ]
    if img_size != 256:
        ops.append(A.Resize(height=img_size, width=img_size, interpolation=cv2.INTER_LINEAR))
    ops.append(A.Normalize(mean=tuple(mean), std=tuple(std), max_pixel_value=255.0))
    artifact_aug = SyntheticTelescopeArtifacts(p=artifact_aug_p) if artifact_aug_p > 0.0 else None
    return GalaxyTransform(
        pipeline=A.Compose(ops),
        preprocess=preprocess,
        asinh_alpha=asinh_alpha,
        artifact_aug=artifact_aug,
    )


def get_val_transform(
    img_size: int = 256,
    mean: Sequence[float] = (0.485, 0.456, 0.406),
    std: Sequence[float] = (0.229, 0.224, 0.225),
    preprocess: str = "rgb",
    asinh_alpha: float = 15.0,
) -> Callable[[np.ndarray], torch.Tensor]:
    ops: list = []
    if img_size != 256:
        ops.append(A.Resize(height=img_size, width=img_size, interpolation=cv2.INTER_LINEAR))
    ops.append(A.Normalize(mean=tuple(mean), std=tuple(std), max_pixel_value=255.0))
    return GalaxyTransform(
        pipeline=A.Compose(ops),
        preprocess=preprocess,
        asinh_alpha=asinh_alpha,
        artifact_aug=None,
    )


def get_d4_views(batch: torch.Tensor) -> list[torch.Tensor]:
    """Generate 8 deterministic D4 dihedral views directly on GPU tensors (B, C, H, W)."""
    views: list[torch.Tensor] = []
    for k in range(4):
        rot = torch.rot90(batch, k=k, dims=(-2, -1))
        views.append(rot)
        views.append(torch.flip(rot, dims=(-1,)))
    return views
