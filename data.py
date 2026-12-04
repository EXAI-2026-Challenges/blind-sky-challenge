"""Dataset loading, fixed 5-fold/LOCO splits, Lupton 6-ch transform, photometric-safe augs, and physics OE."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from typing import Callable, Optional, Sequence

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import albumentations as A
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedKFold, train_test_split
import torch
from torch.utils.data import Dataset

from config import DEFAULT_CACHE_DIR, KNOWN_CLASSES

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


def _decode_one(path: Path) -> np.ndarray:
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
    """Load pre-decoded uint8 (N, 256, 256, 3) images from cache/_decoded_images/ or build once."""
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
        for i, im_arr in enumerate(ex.map(_decode_one, paths)):
            arr[i] = im_arr
    np.save(npy_path, arr)
    np.save(ids_path, ids)
    return arr


# ---------------------------------------------------------------------------
# Fixed Deterministic Splits (Stratified 5-Fold, LOCO 5-Fold, Holdout)
# ---------------------------------------------------------------------------

def build_holdout_split(df: pd.DataFrame, val_ratio: float = 0.15, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    all_idx = np.arange(len(df))
    tr, va = train_test_split(all_idx, test_size=val_ratio, random_state=seed, stratify=df["label"].to_numpy())
    return np.sort(tr), np.sort(va)


def build_stratified_folds(df: pd.DataFrame, n_splits: int = 5, seed: int = 42) -> list[dict]:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    out = []
    for fold, (tr, va) in enumerate(skf.split(df, df["label"].to_numpy())):
        out.append({"fold": fold, "train_idx": np.sort(tr), "val_idx": np.sort(va)})
    return out


def build_loco_folds(df: pd.DataFrame, val_ratio: float = 0.20, seed: int = 42) -> list[dict]:
    labels_str = df["label"].to_numpy()
    classes = list(KNOWN_CLASSES)
    out = []
    for fold, ood_cls in enumerate(classes):
        known_cls = [c for c in classes if c != ood_cls]
        id_idx = np.where(labels_str != ood_cls)[0]
        ood_idx = np.where(labels_str == ood_cls)[0]
        tr_pos, va_pos = train_test_split(
            np.arange(len(id_idx)),
            test_size=val_ratio,
            random_state=seed + fold,
            stratify=labels_str[id_idx],
        )
        out.append(
            {
                "fold": fold,
                "ood_class": ood_cls,
                "known_classes": known_cls,
                "train_idx": np.sort(id_idx[tr_pos]),
                "val_id_idx": np.sort(id_idx[va_pos]),
                "val_ood_idx": np.sort(ood_idx),
            }
        )
    return out


# ---------------------------------------------------------------------------
# Lupton Luminance-Preserving Asinh 6-Channel Transform & Photometric-Safe Augs
# ---------------------------------------------------------------------------

def lupton_asinh_rgb(image_u8: np.ndarray, alpha: float = 10.0) -> np.ndarray:
    """Lupton-style luminance-preserving asinh stretch returning float32 in [0, 1]."""
    x = image_u8.astype(np.float32) * (1.0 / 255.0)
    lum = (x[..., 0] + x[..., 1] + x[..., 2]) * (1.0 / 3.0)
    denom = float(np.arcsinh(alpha))
    lum_s = np.arcsinh(alpha * lum) / denom
    scale = lum_s / np.maximum(lum, 1e-6)
    return np.clip(x * scale[..., None], 0.0, 1.0)


class TelescopeArtifactAug:
    """Outer-annulus synthetic telescope artifacts (satellite streak, bright star, small cutout)."""

    def __init__(self, p: float = 0.15) -> None:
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
    """Photometric-safe spatial transform producing either 3-ch RGB or 6-ch [RGB, Lupton-asinh-RGB] tensors.

    NEVER applies color, hue, saturation, or per-channel brightness jitter.
    """

    def __init__(
        self,
        spatial: A.Compose | None,
        mean: Sequence[float],
        std: Sequence[float],
        use_asinh_6ch: bool = True,
        asinh_alpha: float = 10.0,
        artifact_aug: TelescopeArtifactAug | None = None,
    ) -> None:
        self.spatial = spatial
        self.mean = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
        self.use_asinh_6ch = bool(use_asinh_6ch)
        self.asinh_alpha = float(asinh_alpha)
        self.artifact_aug = artifact_aug

    def __call__(self, image_u8: np.ndarray) -> torch.Tensor:
        img = image_u8
        if self.artifact_aug is not None:
            img = self.artifact_aug(img)
        if self.spatial is not None:
            img = self.spatial(image=img)["image"]
        raw_norm = (img.astype(np.float32) * (1.0 / 255.0) - self.mean) / self.std
        if self.use_asinh_6ch:
            asinh_norm = (lupton_asinh_rgb(img, alpha=self.asinh_alpha) - self.mean) / self.std
            out = np.concatenate([raw_norm, asinh_norm], axis=-1)  # (H, W, 6)
        else:
            out = raw_norm  # (H, W, 3)
        return torch.from_numpy(np.ascontiguousarray(out.transpose(2, 0, 1))).float()


def make_train_transform(
    img_size: int = 256,
    mean: Sequence[float] = (0.485, 0.456, 0.406),
    std: Sequence[float] = (0.229, 0.224, 0.225),
    use_asinh_6ch: bool = True,
    asinh_alpha: float = 10.0,
    artifact_aug_p: float = 0.15,
) -> Callable[[np.ndarray], torch.Tensor]:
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
    return GalaxyImageTransform(
        spatial=A.Compose(ops),
        mean=mean,
        std=std,
        use_asinh_6ch=use_asinh_6ch,
        asinh_alpha=asinh_alpha,
        artifact_aug=TelescopeArtifactAug(p=artifact_aug_p) if artifact_aug_p > 0.0 else None,
    )


def make_eval_transform(
    img_size: int = 256,
    mean: Sequence[float] = (0.485, 0.456, 0.406),
    std: Sequence[float] = (0.229, 0.224, 0.225),
    use_asinh_6ch: bool = True,
    asinh_alpha: float = 10.0,
) -> Callable[[np.ndarray], torch.Tensor]:
    ops: list = []
    if img_size != 256:
        ops.append(A.Resize(height=img_size, width=img_size, interpolation=cv2.INTER_LINEAR))
    return GalaxyImageTransform(
        spatial=A.Compose(ops) if ops else None,
        mean=mean,
        std=std,
        use_asinh_6ch=use_asinh_6ch,
        asinh_alpha=asinh_alpha,
        artifact_aug=None,
    )


# ---------------------------------------------------------------------------
# Run 2 Physics Pixel-Space Outlier Exposure (GPU-native, zero external data)
# ---------------------------------------------------------------------------

def synthesize_physics_oe_batch(images: torch.Tensor) -> torch.Tensor:
    """Create physics-inspired synthetic morphological anomalies on GPU from a training minibatch.

    Modes (randomly selected per batch):
      0: Dual-core merger (overlay off-center rotated partner galaxy with smooth addition)
      1: Polar swirl distortion (azimuthal shear proportional to radius breaking disk geometry)
      2: Concentric ring scramble (permute radial annuli while keeping exact color distribution)
    """
    b, c, h, w = images.shape
    device = images.device
    mode = int(torch.randint(0, 3, (1,)).item())

    if mode == 0 and b >= 2:
        # Dual-core tidal merger: add shifted/rotated partner galaxy
        perm = torch.roll(torch.arange(b, device=device), shifts=1)
        partner = torch.rot90(images[perm], k=int(torch.randint(1, 4, (1,)).item()), dims=(-2, -1))
        dy = int(torch.randint(18, 48, (1,)).item()) * (1 if torch.rand(1).item() > 0.5 else -1)
        dx = int(torch.randint(18, 48, (1,)).item()) * (1 if torch.rand(1).item() > 0.5 else -1)
        partner_s = torch.roll(partner, shifts=(dy, dx), dims=(-2, -1))
        alpha = float(torch.empty(1).uniform_(0.45, 0.70).item())
        return alpha * images + (1.0 - alpha) * partner_s

    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, device=device),
        torch.linspace(-1.0, 1.0, w, device=device),
        indexing="ij",
    )
    rr = torch.sqrt(xx * xx + yy * yy)
    theta = torch.atan2(yy, xx)

    if mode == 1:
        # Polar swirl twist (strong angular shear in mid-galaxy)
        strength = float(torch.empty(1).uniform_(2.2, 4.2).item()) * (1.0 if torch.rand(1).item() > 0.5 else -1.0)
        dtheta = strength * torch.exp(-2.5 * rr)
        new_th = theta + dtheta
        gx = (rr * torch.cos(new_th)).clamp(-1.0, 1.0)
        gy = (rr * torch.sin(new_th)).clamp(-1.0, 1.0)
        grid = torch.stack([gx, gy], dim=-1).unsqueeze(0).expand(b, -1, -1, -1)
        return torch.nn.functional.grid_sample(images, grid, mode="bilinear", padding_mode="reflection", align_corners=True)

    # Mode 2: Concentric radial ring permutation (creates unphysical multi-ring morphology)
    n_rings = 6
    edges = torch.linspace(0.0, 0.95, n_rings + 1, device=device)
    ring_perm = torch.randperm(n_rings, device=device)
    out = images.clone()
    for i in range(n_rings):
        j = int(ring_perm[i].item())
        if i == j:
            continue
        r_src_0, r_src_1 = edges[i], edges[i + 1]
        r_dst_0, r_dst_1 = edges[j], edges[j + 1]
        mask = (rr >= r_src_0) & (rr < r_src_1)
        # Map radius linearly from [r_src_0, r_src_1] -> [r_dst_0, r_dst_1]
        r_mapped = r_dst_0 + (rr - r_src_0) * ((r_dst_1 - r_dst_0) / (r_src_1 - r_src_0 + 1e-6))
        gx = (r_mapped * torch.cos(theta)).clamp(-1.0, 1.0)
        gy = (r_mapped * torch.sin(theta)).clamp(-1.0, 1.0)
        grid = torch.stack([gx, gy], dim=-1).unsqueeze(0).expand(b, -1, -1, -1)
        sampled = torch.nn.functional.grid_sample(images, grid, mode="bilinear", padding_mode="reflection", align_corners=True)
        out = torch.where(mask[None, None, :, :], sampled, out)
    return out


class GalaxyDataset(Dataset):
    """RAM-backed galaxy dataset returning (tensor, label, idx) or (tensor, id)."""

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
