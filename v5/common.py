"""Shared helpers for v5 train / evaluate / predict."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from astro_features import ASTRO_DIM, extract_astro_batch
from config import CLASS_TO_IDX, OODConfig
from data import build_holdout_split, load_or_build_image_cache, load_test_df, load_train_df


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
    return torch.float16  # T4 / P100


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


def load_train_bundle(data_dir: Path, cache_dir: Path) -> dict:
    """STRICTLY TEST-FREE: train images, labels, 88-D astro, and the fixed 85/15 (seed 42) split."""
    df = load_train_df(data_dir)
    images = load_or_build_image_cache(df, data_dir / "train", "train", cache_root=cache_dir)
    astro = _astro_cached(images, cache_dir, "train")
    y = df["label"].map(CLASS_TO_IDX).to_numpy(np.int64)
    cfg = OODConfig()
    tr_idx, va_idx = build_holdout_split(df, cfg.val_ratio, cfg.seed)
    return {"df": df, "images": images, "astro": astro, "y": y, "tr_idx": tr_idx, "va_idx": va_idx}


def load_test_bundle(data_dir: Path, cache_dir: Path) -> dict:
    """Evaluation / prediction only (never imported by train_v5)."""
    df = load_test_df(data_dir)
    images = load_or_build_image_cache(df, data_dir / "test", "test", cache_root=cache_dir)
    astro = _astro_cached(images, cache_dir, "test")
    return {"df": df, "ids": df["id"].astype(str).to_numpy(), "images": images, "astro": astro}


def save_feats(path: Path, feats: dict[str, dict[str, np.ndarray]], **extra: np.ndarray) -> None:
    flat = {f"{v}__{k}": a for v, d in feats.items() for k, a in d.items()}
    flat.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **flat)


def load_feats(path: Path) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, np.ndarray]]:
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


def _json_default(o):
    try:
        return float(o)
    except (TypeError, ValueError):
        return str(o)


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_json_default), encoding="utf-8")
