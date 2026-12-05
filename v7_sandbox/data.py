"""Dataset loading, 85/15 split, photometric-safe 3-ch & 6-ch Lupton-asinh transforms, and Targeted Pixel-Space Morphological OE."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
from typing import Callable, Optional, Sequence

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import albumentations as A
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from config import DEFAULT_CACHE_DIR

IMG_H, IMG_W = 256, 256
SUPPORTED_EXTS = (".jpg", ".jpeg", ".png", ".webp")


def resolve_image_path(images_dir: Path, img_id: str) -> Path:
    raw = images_dir / img_id
    if raw.is_file():
        return raw
    for ext in SUPPORTED_EXTS:
        cand = images_dir / f"{img_id}{ext}"
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Missing image '{img_id}' in '{images_dir}'")


def decode_one(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im = im.convert("RGB")
        if im.size != (IMG_W, IMG_H):
            im = im.resize((IMG_W, IMG_H), Image.Resampling.BILINEAR)
        return np.asarray(im, dtype=np.uint8)


def load_train_df(data_dir: str | Path) -> pd.DataFrame:
    df = pd.read_csv(Path(data_dir) / "train.csv")[["id", "label"]].copy()
    df["id"] = df["id"].astype(str)
    df["label"] = df["label"].astype(str)
    return df.reset_index(drop=True)


def load_test_df(data_dir: str | Path) -> pd.DataFrame:
    df = pd.read_csv(Path(data_dir) / "test.csv")
    return pd.DataFrame({"id": df["id"].astype(str)}).reset_index(drop=True)


def load_or_build_image_cache(
    df: pd.DataFrame,
    images_dir: str | Path,
    split_name: str,
    cache_root: str | Path = DEFAULT_CACHE_DIR,
    num_threads: int = 16,
) -> np.ndarray:
    cache_dir = Path(cache_root) / "_decoded_images"
    cache_dir.mkdir(parents=True, exist_ok=True)
    npy_path = cache_dir / f"{split_name}_images.npy"
    ids_path = cache_dir / f"{split_name}_ids.npy"
    ids = np.asarray(df["id"].astype(str).tolist(), dtype=str)

    if npy_path.is_file() and ids_path.is_file():
        cached_ids = np.load(ids_path, allow_pickle=False)
        if len(cached_ids) == len(ids) and np.array_equal(cached_ids, ids):
            return np.load(npy_path, mmap_mode=None)

    img_dir = Path(images_dir)
    paths = [resolve_image_path(img_dir, img_id) for img_id in ids]
    print(f"[data] Pre-decoding {len(paths)} '{split_name}' images -> {npy_path} ...", flush=True)
    arr = np.empty((len(paths), IMG_H, IMG_W, 3), dtype=np.uint8)
    with ThreadPoolExecutor(max_workers=num_threads) as ex:
        for i, im_arr in enumerate(ex.map(decode_one, paths)):
            arr[i] = im_arr
    np.save(npy_path, arr)
    np.save(ids_path, ids)
    return arr


def build_holdout_split(df: pd.DataFrame, val_ratio: float = 0.15, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic 85/15 stratified holdout split (N_train=8500, N_val=1500)."""
    all_idx = np.arange(len(df))
    tr, va = train_test_split(all_idx, test_size=val_ratio, random_state=seed, stratify=df["label"].to_numpy())
    return np.sort(tr), np.sort(va)


def lupton_asinh_rgb_np(image_u8: np.ndarray, alpha: float = 10.0) -> np.ndarray:
    x = image_u8.astype(np.float32) * (1.0 / 255.0)
    lum = (x[..., 0] + x[..., 1] + x[..., 2]) * (1.0 / 3.0)
    denom = float(np.arcsinh(alpha))
    lum_s = np.arcsinh(alpha * lum) / denom
    scale = lum_s / np.maximum(lum, 1e-6)
    return np.clip(x * scale[..., None], 0.0, 1.0)


def lupton_asinh_rgb_torch(rgb01: torch.Tensor, alpha: float = 10.0) -> torch.Tensor:
    """GPU-native luminance-preserving Lupton asinh stretch on (B, 3, H, W) in [0, 1]."""
    lum = rgb01.mean(dim=1, keepdim=True)
    lum_s = torch.asinh(alpha * lum) / math.asinh(alpha)
    scale = lum_s / lum.clamp_min(1e-6)
    return (rgb01 * scale).clamp(0.0, 1.0)


class TelescopeArtifactAug:
    """Outer-annulus synthetic telescope artifacts (satellite streak, bright star, small cutout)."""

    def __init__(self, p: float = 0.12) -> None:
        self.p = float(p)

    def __call__(self, img: np.ndarray) -> np.ndarray:
        if self.p <= 0.0 or np.random.random() >= self.p:
            return img
        out = img.copy()
        h, w, _ = out.shape
        mode = np.random.choice(["streak", "star", "cutout"], p=[0.45, 0.35, 0.20])
        if mode == "streak":
            e1 = np.random.randint(0, 4)
            e2 = (e1 + np.random.choice([1, 2, 3])) % 4

            def _edge_pt(e: int) -> tuple[int, int]:
                if e == 0:
                    return int(np.random.randint(0, w)), 0
                if e == 1:
                    return w - 1, int(np.random.randint(0, h))
                if e == 2:
                    return int(np.random.randint(0, w)), h - 1
                return 0, int(np.random.randint(0, h))

            p1, p2 = _edge_pt(e1), _edge_pt(e2)
            ch = int(np.random.randint(0, 3))
            col = [0, 0, 0]
            col[ch] = int(np.random.randint(150, 255))
            ov = out.copy()
            cv2.line(ov, p1, p2, tuple(col), thickness=int(np.random.choice([1, 2, 3])), lineType=cv2.LINE_AA)
            a = float(np.random.uniform(0.55, 0.90))
            out = np.clip(out.astype(np.float32) * (1.0 - a) + ov.astype(np.float32) * a, 0, 255).astype(np.uint8)
        elif mode == "star":
            ang = np.random.uniform(0.0, 2.0 * np.pi)
            rad_c = np.random.uniform(68.0, 118.0)
            cx = int(np.clip(w * 0.5 + rad_c * np.cos(ang), 8, w - 9))
            cy = int(np.clip(h * 0.5 + rad_c * np.sin(ang), 8, h - 9))
            sigma = float(np.random.uniform(3.5, 8.5))
            r = int(min(max(12, sigma * 3.5), 32))
            x0, x1 = max(0, cx - r), min(w, cx + r + 1)
            y0, y1 = max(0, cy - r), min(h, cy + r + 1)
            yy, xx = np.mgrid[y0:y1, x0:x1]
            psf = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma * sigma)).astype(np.float32)
            tint = np.array([np.random.uniform(0.7, 1.0), np.random.uniform(0.7, 1.0), np.random.uniform(0.6, 1.0)], dtype=np.float32)
            peak = float(np.random.uniform(180.0, 255.0))
            out[y0:y1, x0:x1] = np.clip(out[y0:y1, x0:x1].astype(np.float32) + psf[..., None] * (peak * tint), 0, 255).astype(np.uint8)
        else:
            ang = np.random.uniform(0.0, 2.0 * np.pi)
            rad_c = np.random.uniform(65.0, 110.0)
            cx = int(np.clip(w * 0.5 + rad_c * np.cos(ang), 12, w - 13))
            cy = int(np.clip(h * 0.5 + rad_c * np.sin(ang), 12, h - 13))
            sz = int(np.random.randint(12, 24))
            x0, x1 = max(0, cx - sz // 2), min(w, cx + sz // 2)
            y0, y1 = max(0, cy - sz // 2), min(h, cy + sz // 2)
            bg = np.median(out[:16, :, :], axis=(0, 1)).astype(np.uint8)
            out[y0:y1, x0:x1] = bg
        return out


class GalaxyImageTransform:
    """Photometric-safe 3-ch RGB or 6-ch [RGB, Lupton-asinh] transform (zero color/brightness jitter)."""

    def __init__(
        self,
        spatial: A.Compose | None,
        in_chans: int,
        mean: Sequence[float],
        std: Sequence[float],
        asinh_alpha: float = 10.0,
        artifact_aug: TelescopeArtifactAug | None = None,
    ) -> None:
        self.spatial = spatial
        self.in_chans = int(in_chans)
        self.mean = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
        self.asinh_alpha = float(asinh_alpha)
        self.artifact_aug = artifact_aug

    def __call__(self, image_u8: np.ndarray) -> torch.Tensor:
        img = self.artifact_aug(image_u8) if self.artifact_aug is not None else image_u8
        if self.spatial is not None:
            img = self.spatial(image=img)["image"]
        raw = (img.astype(np.float32) * (1.0 / 255.0) - self.mean) / self.std
        if self.in_chans == 6:
            asinh = (lupton_asinh_rgb_np(img, alpha=self.asinh_alpha) - self.mean) / self.std
            out = np.concatenate([raw, asinh], axis=-1)
        else:
            out = raw
        return torch.from_numpy(np.ascontiguousarray(out.transpose(2, 0, 1))).float()


class OuterStarAug:
    """Strictly outer-frame foreground PSF star augmentation (p=0.15, radius in [78, 120]px, NEVER inside core)."""

    def __init__(self, p: float = 0.15) -> None:
        self.p = float(p)
        yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
        self.yy = yy
        self.xx = xx

    def __call__(self, image_u8: np.ndarray) -> np.ndarray:
        if self.p <= 0.0 or np.random.random() >= self.p:
            return image_u8
        out = image_u8.astype(np.float32)
        h, w = out.shape[:2]
        cy, cx = (h - 1) * 0.5, (w - 1) * 0.5
        ang = float(np.random.uniform(0.0, 2.0 * math.pi))
        rad = float(np.random.uniform(78.0, 120.0))
        sy = float(np.clip(cy + rad * math.sin(ang), 4.0, h - 5.0))
        sx = float(np.clip(cx + rad * math.cos(ang), 4.0, w - 5.0))
        sig = float(np.random.uniform(1.5, 3.0))
        amp = float(np.random.uniform(90.0, 220.0))
        # Natural stellar warm/white color tint (never extreme unnatural neon)
        tint = np.array(
            [np.random.uniform(0.85, 1.0), np.random.uniform(0.85, 1.0), np.random.uniform(0.80, 1.0)],
            dtype=np.float32,
        )
        y0, y1 = max(0, int(sy - 5 * sig)), min(h, int(sy + 5 * sig) + 1)
        x0, x1 = max(0, int(sx - 5 * sig)), min(w, int(sx + 5 * sig) + 1)
        d2 = (self.yy[y0:y1, x0:x1] - sy) ** 2 + (self.xx[y0:y1, x0:x1] - sx) ** 2
        psf = np.exp(-0.5 * d2 / (sig * sig)) * amp
        out[y0:y1, x0:x1] += psf[:, :, None] * tint[None, None, :]
        return np.clip(out, 0.0, 255.0).astype(np.uint8)


def make_train_transform(
    img_size: int,
    in_chans: int,
    mean: Sequence[float],
    std: Sequence[float],
    asinh_alpha: float = 10.0,
    artifact_aug_p: float = 0.0,
    outer_star_p: float = 0.0,
) -> Callable[[np.ndarray], torch.Tensor]:
    ops: list = [
        A.RandomRotate90(p=1.0),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Affine(
            scale=(0.95, 1.05),
            translate_percent={"x": (-0.04, 0.04), "y": (-0.04, 0.04)},
            rotate=(-180.0, 180.0),
            interpolation=cv2.INTER_CUBIC,
            border_mode=cv2.BORDER_REFLECT_101,
            p=0.85,
        ),
    ]
    if img_size != 256:
        ops.append(A.Resize(height=img_size, width=img_size, interpolation=cv2.INTER_CUBIC))
    aug = OuterStarAug(p=outer_star_p) if outer_star_p > 0.0 else (TelescopeArtifactAug(p=artifact_aug_p) if artifact_aug_p > 0.0 else None)
    return GalaxyImageTransform(
        spatial=A.Compose(ops),
        in_chans=in_chans,
        mean=mean,
        std=std,
        asinh_alpha=asinh_alpha,
        artifact_aug=aug,
    )


class DualNormGalaxyDataset(Dataset):
    """Applies ONE shared photometric-safe spatial aug per image, then returns (x_teacher, x_student, label)."""

    def __init__(
        self,
        images: np.ndarray,
        indices: np.ndarray,
        labels: np.ndarray,
        img_size: int,
        teacher_mean: Sequence[float],
        teacher_std: Sequence[float],
        student_mean: Sequence[float],
        student_std: Sequence[float],
        train: bool = True,
    ) -> None:
        self.images = images
        self.indices = np.asarray(indices, dtype=np.int64)
        self.labels = np.asarray(labels, dtype=np.int64)
        ops: list = []
        if train:
            ops.extend([
                A.RandomRotate90(p=1.0),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.Affine(
                    scale=(0.95, 1.05),
                    translate_percent={"x": (-0.04, 0.04), "y": (-0.04, 0.04)},
                    rotate=(-180.0, 180.0),
                    interpolation=cv2.INTER_CUBIC,
                    border_mode=cv2.BORDER_REFLECT_101,
                    p=0.85,
                ),
            ])
        if img_size != 256:
            ops.append(A.Resize(height=img_size, width=img_size, interpolation=cv2.INTER_CUBIC))
        self.spatial = A.Compose(ops) if ops else None
        self.t_mean = np.asarray(teacher_mean, dtype=np.float32).reshape(1, 1, 3)
        self.t_std = np.asarray(teacher_std, dtype=np.float32).reshape(1, 1, 3)
        self.s_mean = np.asarray(student_mean, dtype=np.float32).reshape(1, 1, 3)
        self.s_std = np.asarray(student_std, dtype=np.float32).reshape(1, 1, 3)
        self.same_norm = bool(np.allclose(self.t_mean, self.s_mean) and np.allclose(self.t_std, self.s_std))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        img = np.array(self.images[self.indices[i]], copy=True)
        if self.spatial is not None:
            img = self.spatial(image=img)["image"]
        f01 = img.astype(np.float32) * (1.0 / 255.0)
        xt = (f01 - self.t_mean) / self.t_std
        t_tensor = torch.from_numpy(np.ascontiguousarray(xt.transpose(2, 0, 1))).float()
        if self.same_norm:
            s_tensor = t_tensor
        else:
            xs = (f01 - self.s_mean) / self.s_std
            s_tensor = torch.from_numpy(np.ascontiguousarray(xs.transpose(2, 0, 1))).float()
        return t_tensor, s_tensor, int(self.labels[i])


def make_eval_transform(
    img_size: int,
    in_chans: int,
    mean: Sequence[float],
    std: Sequence[float],
    asinh_alpha: float = 10.0,
) -> Callable[[np.ndarray], torch.Tensor]:
    ops: list = []
    if img_size != 256:
        ops.append(A.Resize(height=img_size, width=img_size, interpolation=cv2.INTER_CUBIC))
    return GalaxyImageTransform(
        spatial=A.Compose(ops) if ops else None,
        in_chans=in_chans,
        mean=mean,
        std=std,
        asinh_alpha=asinh_alpha,
        artifact_aug=None,
    )


# ---------------------------------------------------------------------------
# Targeted Pixel-Space Morphological OE (GPU-native, zero external data)
# ---------------------------------------------------------------------------

def synthesize_targeted_oe_batch(
    images: torch.Tensor,
    in_chans: int = 3,
    mean: Sequence[float] = (0.0, 0.0, 0.0),
    std: Sequence[float] = (1.0, 1.0, 1.0),
    asinh_alpha: float = 10.0,
) -> torch.Tensor:
    """Generate targeted morphological anomalies on GPU (clamped in [0, 1] RGB, then re-encoded to 3ch or 6ch).

    Distribution:
      35% Ultra-blue clumpy irregulars (targets vega sink)
      35% Mergers (17.5% dual-core tidal merger) & warped spirals (17.5% azimuthal polar swirl) (naos/vega sink)
      15% Concentric ring scramble (6 radial annuli)
      15% Aligned central dust-lane trough (targets altair sink)
    """
    b, _, h, w = images.shape
    device = images.device
    m_t = torch.tensor(mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    s_t = torch.tensor(std, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    # Recover clean [0, 1] RGB base tensor
    rgb = (images[:, :3].float() * s_t + m_t).clamp(0.0, 1.0)
    u = float(torch.rand(1).item())

    yy_px, xx_px = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32),
        indexing="ij",
    )
    cy, cx = (h - 1) * 0.5, (w - 1) * 0.5
    yy = (yy_px - cy) / (h * 0.5)  # [-1, 1]
    xx = (xx_px - cx) / (w * 0.5)
    rr = torch.sqrt(xx * xx + yy * yy)
    theta = torch.atan2(yy, xx)

    if u < 0.35:
        # Mode 0 (35%): Ultra-blue clumpy irregulars (4-8 localized star-forming clumps + mild sinusoidal warp)
        out = rgb.clone()
        n_clumps = int(torch.randint(4, 9, (1,)).item())
        tint = torch.tensor([0.25, 0.65, 1.0], device=device, dtype=torch.float32).view(1, 3, 1, 1)
        r_scale = h / 256.0
        for _ in range(n_clumps):
            ang = torch.empty(b, device=device).uniform_(0.0, 2.0 * math.pi)
            rad = torch.empty(b, device=device).uniform_(15.0 * r_scale, 70.0 * r_scale)
            px = cx + rad * torch.cos(ang)
            py = cy + rad * torch.sin(ang)
            sig = torch.empty(b, device=device).uniform_(2.5 * r_scale, 6.0 * r_scale)
            pk = torch.empty(b, device=device).uniform_(0.25, 0.65)
            d2 = (xx_px[None, :, :] - px[:, None, None]) ** 2 + (yy_px[None, :, :] - py[:, None, None]) ** 2
            gauss = torch.exp(-d2 / (2.0 * sig[:, None, None] ** 2)) * pk[:, None, None]
            out = out + gauss[:, None, :, :] * tint
        # Mild sinusoidal spatial warp
        amp = float(torch.empty(1).uniform_(0.03, 0.06).item())
        freq = float(torch.empty(1).uniform_(2.5, 4.5).item())
        phase = float(torch.empty(1).uniform_(0.0, 2.0 * math.pi).item())
        gx = (xx + amp * torch.sin(freq * yy + phase)).clamp(-1.0, 1.0)
        gy = (yy + amp * torch.cos(freq * xx + phase)).clamp(-1.0, 1.0)
        grid = torch.stack([gx, gy], dim=-1).unsqueeze(0).expand(b, -1, -1, -1)
        oe_rgb = F.grid_sample(out.clamp(0.0, 1.0), grid, mode="bilinear", padding_mode="reflection", align_corners=True).clamp(0.0, 1.0)

    elif u < 0.525 and b >= 2:
        # Mode 1a (17.5%): Dual-core tidal merger (rotated shifted partner galaxy)
        perm = torch.roll(torch.arange(b, device=device), shifts=1)
        partner = torch.rot90(rgb[perm], k=int(torch.randint(1, 4, (1,)).item()), dims=(-2, -1))
        r_scale = h / 256.0
        dy = int(round(float(torch.empty(1).uniform_(16.0, 44.0).item()) * r_scale)) * (1 if torch.rand(1).item() > 0.5 else -1)
        dx = int(round(float(torch.empty(1).uniform_(16.0, 44.0).item()) * r_scale)) * (1 if torch.rand(1).item() > 0.5 else -1)
        partner_s = torch.roll(partner, shifts=(dy, dx), dims=(-2, -1))
        alpha = float(torch.empty(1).uniform_(0.45, 0.70).item())
        oe_rgb = (alpha * rgb + (1.0 - alpha) * partner_s).clamp(0.0, 1.0)

    elif u < 0.70:
        # Mode 1b (17.5%): Azimuthal polar swirl distortion
        strength = float(torch.empty(1).uniform_(2.2, 4.2).item()) * (1.0 if torch.rand(1).item() > 0.5 else -1.0)
        new_th = theta + strength * torch.exp(-2.5 * rr)
        gx = (rr * torch.cos(new_th)).clamp(-1.0, 1.0)
        gy = (rr * torch.sin(new_th)).clamp(-1.0, 1.0)
        grid = torch.stack([gx, gy], dim=-1).unsqueeze(0).expand(b, -1, -1, -1)
        oe_rgb = F.grid_sample(rgb, grid, mode="bilinear", padding_mode="reflection", align_corners=True).clamp(0.0, 1.0)

    elif u < 0.85:
        # Mode 2 (15%): Concentric ring scramble (6 radial annuli in [0.0, 0.95])
        n_rings = 6
        edges = torch.linspace(0.0, 0.95, n_rings + 1, device=device)
        rperm = torch.randperm(n_rings, device=device)
        oe_rgb = rgb.clone()
        for i in range(n_rings):
            j = int(rperm[i].item())
            if i == j:
                continue
            r0, r1 = edges[i], edges[i + 1]
            d0, d1 = edges[j], edges[j + 1]
            mask = (rr >= r0) & (rr < r1)
            r_map = d0 + (rr - r0) * ((d1 - d0) / (r1 - r0 + 1e-6))
            gx = (r_map * torch.cos(theta)).clamp(-1.0, 1.0)
            gy = (r_map * torch.sin(theta)).clamp(-1.0, 1.0)
            grid = torch.stack([gx, gy], dim=-1).unsqueeze(0).expand(b, -1, -1, -1)
            samp = F.grid_sample(rgb, grid, mode="bilinear", padding_mode="reflection", align_corners=True)
            oe_rgb = torch.where(mask[None, None, :, :], samp, oe_rgb)
        oe_rgb = oe_rgb.clamp(0.0, 1.0)

    else:
        # Mode 3 (15%): Aligned central reddened dust-lane trough (width 4-10px, random angle, attenuates B > G > R)
        ang = torch.empty(b, device=device).uniform_(0.0, math.pi)
        width = torch.empty(b, device=device).uniform_(4.0, 10.0) * (h / 256.0)
        # Signed distance to line through center at angle `ang`
        dist_line = torch.abs(
            (xx_px[None, :, :] - cx) * (-torch.sin(ang)[:, None, None])
            + (yy_px[None, :, :] - cy) * torch.cos(ang)[:, None, None]
        )
        # Radial taper so trough spans the galaxy disk (r <= 85px)
        rad_px = torch.sqrt((xx_px - cx) ** 2 + (yy_px - cy) ** 2)[None, :, :]
        trough = torch.exp(-0.5 * (dist_line / (width[:, None, None] * 0.5)) ** 2) * torch.exp(-0.5 * (rad_px / (70.0 * h / 256.0)) ** 4)
        # Attenuate B more than R by 0.55-0.85
        atten_b = torch.empty(b, device=device).uniform_(0.55, 0.85)[:, None, None]
        atten_g = atten_b * 0.78
        atten_r = atten_b * 0.52
        atten = torch.stack([atten_r, atten_g, atten_b], dim=1)  # (B, 3, 1, 1)
        oe_rgb = (rgb * (1.0 - atten * trough[:, None, :, :]).clamp(0.05, 1.0)).clamp(0.0, 1.0)

    # Re-encode to exact model input format (3-ch or 6-ch)
    norm_raw = (oe_rgb - m_t) / s_t
    if in_chans == 6:
        norm_asinh = (lupton_asinh_rgb_torch(oe_rgb, alpha=asinh_alpha) - m_t) / s_t
        return torch.cat([norm_raw, norm_asinh], dim=1).to(images.dtype)
    return norm_raw.to(images.dtype)


class GalaxyDataset(Dataset):
    """RAM-backed galaxy dataset returning (tensor, label, local_idx) or (tensor, id)."""

    def __init__(
        self,
        images: np.ndarray,
        indices: np.ndarray,
        transform: Callable[[np.ndarray], torch.Tensor],
        labels: Optional[np.ndarray] = None,
        ids: Optional[np.ndarray] = None,
    ) -> None:
        self.images = images
        self.indices = np.asarray(indices, dtype=np.int64)
        self.transform = transform
        self.labels = np.asarray(labels, dtype=np.int64) if labels is not None else None
        self.ids = ids

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        img = np.array(self.images[self.indices[i]], copy=True)
        tensor = self.transform(img)
        if self.labels is not None:
            return tensor, int(self.labels[i]), int(i)
        if self.ids is not None:
            return tensor, str(self.ids[i])
        return tensor, int(i)


def get_d4_views(batch: torch.Tensor) -> list[torch.Tensor]:
    """Generate 8 deterministic D4 dihedral views on GPU (B, C, H, W)."""
    views: list[torch.Tensor] = []
    for k in range(4):
        rot = torch.rot90(batch, k=k, dims=(-2, -1))
        views.append(rot)
        views.append(torch.flip(rot, dims=(-1,)))
    return views
