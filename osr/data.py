"""Zero-I/O RAM-cached / memory-mapped image loader and CV splitters."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import Dataset

from osr.config import DEFAULT_CACHE_DIR, KNOWN_CLASSES

IMG_H, IMG_W = 256, 256
SUPPORTED_EXTS = (".jpg", ".jpeg", ".png", ".webp")


def get_available_ram_gb() -> float:
    """Return available system RAM in GiB (Linux /proc/meminfo)."""
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                kb = int(line.split()[1])
                return kb / (1024.0 * 1024.0)
    return 0.0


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
    df = pd.read_csv(Path(data_dir) / "train.csv")
    df = df[["id", "label"]].copy()
    df["id"] = df["id"].astype(str)
    df["label"] = df["label"].astype(str)
    return df.reset_index(drop=True)


def load_test_df(data_dir: str | Path) -> pd.DataFrame:
    df = pd.read_csv(Path(data_dir) / "test.csv")
    out = pd.DataFrame({"id": df["id"].astype(str)})
    return out.reset_index(drop=True)


def get_or_build_image_cache(
    df: pd.DataFrame,
    images_dir: str | Path,
    split_name: str,
    cache_root: str | Path = DEFAULT_CACHE_DIR,
    ram_threshold_gb: float = 10.0,
    num_threads: int = 16,
) -> np.ndarray:
    """Pre-decode all uint8 RGB images into a contiguous .npy cache and load into RAM if >=10GB free."""
    cache_dir = Path(cache_root) / "_decoded_images"
    cache_dir.mkdir(parents=True, exist_ok=True)
    npy_path = cache_dir / f"{split_name}_images.npy"
    ids_path = cache_dir / f"{split_name}_ids.npy"

    ids = np.asarray(df["id"].astype(str).tolist(), dtype=str)
    needs_build = True
    if npy_path.is_file() and ids_path.is_file():
        try:
            cached_ids = np.load(ids_path, allow_pickle=False)
            if len(cached_ids) == len(ids) and np.array_equal(cached_ids, ids):
                needs_build = False
        except ValueError:
            # Re-save legacy object-dtype ids array without rebuilding the large images.npy
            cached_ids = np.load(ids_path, allow_pickle=True).astype(str)
            if len(cached_ids) == len(ids) and np.array_equal(cached_ids, ids):
                np.save(ids_path, ids)
                needs_build = False

    if needs_build:
        img_dir = Path(images_dir)
        paths = [resolve_image_path(img_dir, img_id) for img_id in ids]
        print(f"[data] Pre-decoding {len(paths)} '{split_name}' images -> {npy_path} ...", flush=True)
        arr = np.empty((len(paths), IMG_H, IMG_W, 3), dtype=np.uint8)
        with ThreadPoolExecutor(max_workers=num_threads) as ex:
            for idx, img_arr in enumerate(ex.map(_decode_one, paths)):
                arr[idx] = img_arr
        np.save(npy_path, arr)
        np.save(ids_path, ids)
        avail_gb = get_available_ram_gb()
        print(
            f"[data] Cached {split_name} ({arr.nbytes / 1e9:.2f} GB, avail RAM={avail_gb:.1f} GiB)",
            flush=True,
        )
        if avail_gb >= ram_threshold_gb:
            return arr
        del arr

    avail_gb = get_available_ram_gb()
    if avail_gb >= ram_threshold_gb:
        arr = np.load(npy_path, mmap_mode=None)
        print(
            f"[data] Loaded {split_name} into RAM: shape={arr.shape}, {arr.nbytes / 1e9:.2f} GB "
            f"(avail RAM={avail_gb:.1f} GiB)",
            flush=True,
        )
        return arr

    arr = np.load(npy_path, mmap_mode="r")
    print(
        f"[data] Memory-mapped {split_name}: shape={arr.shape} (avail RAM={avail_gb:.1f} GiB < {ram_threshold_gb} GiB)",
        flush=True,
    )
    return arr


class CachedGalaxyDataset(Dataset):
    """Zero-disk-I/O PyTorch Dataset indexing a pre-decoded (N, 256, 256, 3) uint8 array."""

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
        img = self.images[self.indices[i]]
        # Ensure writable copy if transform mutates or mmap is read-only
        tensor = self.transform(np.array(img, copy=True))
        if self.labels is not None:
            return tensor, int(self.labels[i]), int(i)
        if self.ids is not None:
            return tensor, str(self.ids[i])
        return tensor, int(i)


def build_holdout_split(
    df: pd.DataFrame,
    val_ratio: float = 0.10,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Stratified train/val index split over all known classes."""
    all_idx = np.arange(len(df))
    train_idx, val_idx = train_test_split(
        all_idx,
        test_size=val_ratio,
        random_state=seed,
        stratify=df["label"].to_numpy(),
    )
    return np.sort(train_idx), np.sort(val_idx)


def build_kfold_splits(
    df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
) -> list[dict]:
    """Standard stratified K-fold index splits over all known classes."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = []
    for fold, (tr_idx, va_idx) in enumerate(skf.split(df, df["label"].to_numpy())):
        splits.append(
            {
                "fold": fold,
                "train_idx": np.sort(tr_idx),
                "val_idx": np.sort(va_idx),
            }
        )
    return splits


def build_loco_splits(
    df: pd.DataFrame,
    val_ratio: float = 0.20,
    seed: int = 42,
) -> list[dict]:
    """5-Fold Leave-One-Class-Out (LOCO) CV index splits."""
    labels_str = df["label"].to_numpy()
    classes = list(KNOWN_CLASSES)
    splits = []
    for fold_idx, ood_class in enumerate(classes):
        known_classes = [c for c in classes if c != ood_class]
        id_indices = np.where(labels_str != ood_class)[0]
        ood_indices = np.where(labels_str == ood_class)[0]
        id_labels = labels_str[id_indices]
        tr_pos, va_pos = train_test_split(
            np.arange(len(id_indices)),
            test_size=val_ratio,
            random_state=seed + fold_idx,
            stratify=id_labels,
        )
        splits.append(
            {
                "fold": fold_idx,
                "ood_class": ood_class,
                "known_classes": known_classes,
                "train_idx": np.sort(id_indices[tr_pos]),
                "val_id_idx": np.sort(id_indices[va_pos]),
                "val_ood_idx": np.sort(ood_indices),
            }
        )
    return splits
