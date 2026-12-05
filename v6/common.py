"""Shared helpers for v6: exact albumentations preprocessing parity + strict 3-way tr/es/cal split."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader

from astro_features import ASTRO_DIM, extract_astro_batch
from config import CLASS_TO_IDX, OODConfig, UNIT_MEAN, UNIT_STD
from data import (
    GalaxyDataset,
    build_holdout_split,
    get_d4_views,
    load_or_build_image_cache,
    load_test_df,
    load_train_df,
    make_eval_transform,
    make_train_transform,
)
from v5.branch_net import MultiBranchZoobot


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def fast_train_mode(device: torch.device) -> None:
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        torch.set_float32_matmul_precision("high")


def amp_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda" and torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    return torch.float16


def cosine_mult(step: int, total: int, warmup: int, min_ratio: float = 0.01) -> float:
    if total <= 1:
        return 1.0
    if warmup > 0 and step < warmup:
        return float(step + 1) / float(warmup)
    p = min(max((step - warmup) / max(1, total - warmup), 0.0), 1.0)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * p))


def _astro_cached(images: np.ndarray, cache_dir: Path, split: str) -> np.ndarray:
    p = cache_dir / "_decoded_images" / f"{split}_astro_88d.npy"
    if p.is_file():
        arr = np.load(p)
        if arr.shape == (len(images), ASTRO_DIM):
            return arr
    t0 = time.perf_counter()
    arr = extract_astro_batch(images, num_threads=max(2, os.cpu_count() or 4))
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, p)
    print(f"[astro] {split}: 88-D descriptors for {len(images)} images in {time.perf_counter()-t0:.0f}s", flush=True)
    return arr


def load_train_bundle_v6(data_dir: Path, cache_dir: Path, es_size: int = 500, split_seed: int = 42) -> dict:
    """STRICTLY TEST-FREE 3-way split:
      - cal_idx (1,500): IDENTICAL to 85/15 seed=42 holdout; 100% UNTOUCHED by training & early stopping!
      - tr_pool (8,500): all non-cal training images (used to fit bank covariances)
      - tr_idx  (8,000): gradient updates
      - es_idx  (  500): strictly for checkpoint selection (early stopping)
    """
    df = load_train_df(data_dir)
    images = load_or_build_image_cache(df, data_dir / "train", "train", cache_root=cache_dir)
    astro = _astro_cached(images, cache_dir, "train")
    y = df["label"].map(CLASS_TO_IDX).to_numpy(np.int64)
    cfg = OODConfig()
    tr_pool, cal_idx = build_holdout_split(df, cfg.val_ratio, cfg.seed)
    tr_sub, es_sub = train_test_split(
        tr_pool, test_size=es_size, random_state=split_seed + 100, stratify=y[tr_pool]
    )
    tr_idx = np.sort(tr_sub)
    es_idx = np.sort(es_sub)
    assert len(set(tr_idx.tolist()) & set(cal_idx.tolist())) == 0
    assert len(set(es_idx.tolist()) & set(cal_idx.tolist())) == 0
    assert len(set(tr_idx.tolist()) & set(es_idx.tolist())) == 0
    assert len(tr_idx) + len(es_idx) == len(tr_pool)
    return {
        "df": df, "images": images, "astro": astro, "y": y,
        "tr_pool": tr_pool, "tr_idx": tr_idx, "es_idx": es_idx, "cal_idx": cal_idx,
    }


def load_test_bundle_v6(data_dir: Path, cache_dir: Path) -> dict:
    df = load_test_df(data_dir)
    images = load_or_build_image_cache(df, data_dir / "test", "test", cache_root=cache_dir)
    astro = _astro_cached(images, cache_dir, "test")
    return {"df": df, "ids": df["id"].astype(str).to_numpy(), "images": images, "astro": astro}


def make_v6_loaders(images: np.ndarray, idx: np.ndarray, y: np.ndarray | None, train: bool,
                    batch_size: int, num_workers: int = 4, drop_last: bool = False) -> DataLoader:
    tf = make_train_transform(224, 3, UNIT_MEAN, UNIT_STD) if train else make_eval_transform(224, 3, UNIT_MEAN, UNIT_STD)
    ds = GalaxyDataset(images, idx, tf, labels=y[idx] if y is not None else None)
    return DataLoader(
        ds, batch_size=batch_size, shuffle=train, drop_last=drop_last,
        num_workers=num_workers, pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0 and train),
    )


class deterministic_fp32:
    def __init__(self, device: torch.device) -> None:
        self.device = device

    def __enter__(self) -> "deterministic_fp32":
        if self.device.type == "cuda":
            self.prev = (
                torch.backends.cuda.matmul.allow_tf32,
                torch.backends.cudnn.allow_tf32,
                torch.backends.cudnn.benchmark,
                torch.backends.cudnn.deterministic,
            )
            torch.set_float32_matmul_precision("highest")
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
        return self

    def __exit__(self, *exc) -> None:
        if self.device.type == "cuda":
            torch.set_float32_matmul_precision("high")
            (
                torch.backends.cuda.matmul.allow_tf32,
                torch.backends.cudnn.allow_tf32,
                torch.backends.cudnn.benchmark,
                torch.backends.cudnn.deterministic,
            ) = self.prev


def view_key(branch: str | None) -> str:
    return "T" if branch is None else branch


@torch.inference_mode()
def extract_multibranch_alb(
    net: MultiBranchZoobot,
    images: np.ndarray,
    idx: np.ndarray,
    branches: list[str | None],
    device: torch.device,
    batch_size: int = 64,
    num_workers: int = 4,
    use_d4: bool = True,
) -> dict[str, dict[str, np.ndarray]]:
    """Deterministic fp32 8xD4 extraction using exact albumentations cv2.INTER_CUBIC 224_unit transform."""
    net.eval()
    loader = make_v6_loaders(images, idx, y=None, train=False, batch_size=batch_size, num_workers=num_workers)
    acc: dict[str, dict[str, list[np.ndarray]]] = {view_key(b): {} for b in branches}
    with deterministic_fp32(device):
        for batch in loader:
            x = batch[0].to(device, non_blocking=True)
            views = get_d4_views(x) if use_d4 else [x]
            inv_n = 1.0 / float(len(views))
            for b in branches:
                sums: dict[str, torch.Tensor] | None = None
                for v in views:
                    o = net.forward_multilayer(v, branch=b)
                    if sums is None:
                        sums = {k: t.float().clone() for k, t in o.items()}
                    else:
                        for k, t in o.items():
                            sums[k] += t.float()
                assert sums is not None
                dst = acc[view_key(b)]
                for k, t in sums.items():
                    dst.setdefault(k, []).append((t * inv_n).cpu().numpy())
    return {vk: {k: np.concatenate(v, 0).astype(np.float32) for k, v in d.items()} for vk, d in acc.items()}


def save_feats_v6(path: Path, feats: dict[str, dict[str, np.ndarray]], **extra: np.ndarray) -> None:
    flat = {f"{v}__{k}": a for v, d in feats.items() for k, a in d.items()}
    flat.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **flat)


def load_feats_v6(path: Path) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, np.ndarray]]:
    feats: dict[str, dict[str, np.ndarray]] = {}
    extra: dict[str, np.ndarray] = {}
    with np.load(path) as d:
        for k in d.files:
            if "__" in k:
                v, f = k.split("__", 1)
                feats.setdefault(v, {})[f] = d[k]
            else:
                extra[k] = d[k]
    return feats, extra


def write_json(path: Path, obj: dict) -> None:
    def _d(o):
        try:
            return float(o)
        except (TypeError, ValueError):
            return str(o)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_d), encoding="utf-8")
