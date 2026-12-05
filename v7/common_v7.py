"""v7 shared helpers: bit-exact cv2.INTER_CUBIC 224 GPU bank, strict 3-way tr/es/cal split, and fast deterministic fp32 8xD4."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import random
import time

import cv2
cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)
import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split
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


def resolve_data_dir(data_dir: str | Path) -> Path:
    """Auto-discovers Kaggle competition mount when data_dir == 'auto'."""
    s = str(data_dir)
    if s.lower() != "auto":
        p = Path(s)
        if (p / "train.csv").is_file():
            return p
    for root in (Path("data"), Path("../blind-sky/data"), Path("/kaggle/input")):
        if not root.exists():
            continue
        if (root / "train.csv").is_file():
            return root
        for cand in sorted(root.rglob("train.csv")):
            if (cand.parent / "test.csv").is_file():
                return cand.parent
    raise FileNotFoundError(f"Could not locate competition data (train.csv + test.csv) from '{data_dir}'")


def _resize_one_224(im: np.ndarray) -> np.ndarray:
    return cv2.resize(im, (224, 224), interpolation=cv2.INTER_CUBIC)


def load_or_build_224_cache(images_256: np.ndarray, cache_dir: Path, split: str) -> np.ndarray:
    """Pre-resizes uint8 (N,256,256,3) -> (N,224,224,3) via exact cv2.INTER_CUBIC (0.00e+00 identical to albumentations eval)."""
    p = cache_dir / "_decoded_images" / f"{split}_images_224_cubic.npy"
    if p.is_file():
        arr = np.load(p, mmap_mode=None)
        if arr.shape == (len(images_256), 224, 224, 3) and arr.dtype == np.uint8:
            return arr
    t0 = time.perf_counter()
    out = np.empty((len(images_256), 224, 224, 3), dtype=np.uint8)
    with ThreadPoolExecutor(max_workers=max(2, min(16, os.cpu_count() or 4))) as ex:
        for i, res in enumerate(ex.map(_resize_one_224, images_256)):
            out[i] = res
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp.npy")
    np.save(tmp, out)
    os.replace(tmp, p)
    print(f"[cache224] {split}: cv2.INTER_CUBIC {out.shape} in {time.perf_counter()-t0:.1f}s -> {p}", flush=True)
    return out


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


def load_train_bundle_v7(data_dir: str | Path, cache_dir: Path, es_size: int = 500, split_seed: int = 42) -> dict:
    dd = resolve_data_dir(data_dir)
    df = load_train_df(dd)
    images_256 = load_or_build_image_cache(df, dd / "train", "train", cache_root=cache_dir)
    images_224 = load_or_build_224_cache(images_256, cache_dir, "train")
    astro = _astro_cached(images_256, cache_dir, "train")
    y = df["label"].map(CLASS_TO_IDX).to_numpy(np.int64)
    cfg = OODConfig()
    tr_pool, cal_idx = build_holdout_split(df, cfg.val_ratio, cfg.seed)
    tr_sub, es_sub = train_test_split(tr_pool, test_size=es_size, random_state=split_seed + 100, stratify=y[tr_pool])
    tr_idx, es_idx = np.sort(tr_sub), np.sort(es_sub)
    assert len(set(tr_idx.tolist()) & set(cal_idx.tolist())) == 0
    assert len(set(es_idx.tolist()) & set(cal_idx.tolist())) == 0
    assert len(set(tr_idx.tolist()) & set(es_idx.tolist())) == 0
    return {
        "data_dir": dd, "df": df, "images": images_256, "images_224": images_224,
        "astro": astro, "y": y, "tr_pool": tr_pool, "tr_idx": tr_idx, "es_idx": es_idx, "cal_idx": cal_idx,
    }


def load_test_bundle_v7(data_dir: str | Path, cache_dir: Path) -> dict:
    dd = resolve_data_dir(data_dir)
    df = load_test_df(dd)
    images_256 = load_or_build_image_cache(df, dd / "test", "test", cache_root=cache_dir)
    images_224 = load_or_build_224_cache(images_256, cache_dir, "test")
    astro = _astro_cached(images_256, cache_dir, "test")
    return {"data_dir": dd, "df": df, "ids": df["id"].astype(str).to_numpy(), "images": images_256, "images_224": images_224, "astro": astro}


def build_3fold_splits(y: np.ndarray, seed: int = 42, es_size: int = 500) -> list[dict[str, np.ndarray]]:
    """3-fold stratified split covering all 10,000 training images with zero OOF leakage."""
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    folds = []
    for k, (tr_pool, oof_idx) in enumerate(skf.split(np.arange(len(y)), y)):
        tr_sub, es_sub = train_test_split(tr_pool, test_size=es_size, random_state=seed + 200 + k, stratify=y[tr_pool])
        folds.append({
            "tr_pool": np.sort(tr_pool),
            "tr_idx": np.sort(tr_sub),
            "es_idx": np.sort(es_sub),
            "oof_idx": np.sort(oof_idx),
        })
    return folds


class GpuImageBank224:
    """Bit-exact cv2.INTER_CUBIC 224_unit [0,1] image bank.
    Stores uint8 array in VRAM on 15GB T4s for zero CPU overhead; auto-falls back to CPU streaming on smaller GPUs."""

    def __init__(self, images_224_u8: np.ndarray, device: torch.device, max_vram_frac: float = 0.28) -> None:
        self.n = int(len(images_224_u8))
        self.device = device
        arr = torch.from_numpy(np.ascontiguousarray(images_224_u8))
        use_gpu = False
        if device.type == "cuda":
            free_b, total_b = torch.cuda.mem_get_info(device)
            need_b = arr.numel() * arr.element_size()
            if need_b < min(free_b * 0.50, total_b * max_vram_frac):
                use_gpu = True
        self.on_gpu = use_gpu
        self.data = arr.to(device) if use_gpu else arr

    def batch01(self, idx: np.ndarray | torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(idx):
            idx = torch.as_tensor(np.asarray(idx, dtype=np.int64))
        if self.on_gpu:
            x = self.data.index_select(0, idx.to(self.device))
        else:
            x = self.data.index_select(0, idx.cpu()).to(self.device, non_blocking=False)
        return x.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0).contiguous()


def seq_batches(idx: np.ndarray, batch_size: int) -> list[np.ndarray]:
    idx = np.asarray(idx, dtype=np.int64)
    return [idx[i:i + batch_size] for i in range(0, len(idx), batch_size)]


def _worker_init(_worker_id: int) -> None:
    cv2.setNumThreads(0)
    cv2.ocl.setUseOpenCL(False)


def make_train_loader_v7(images_256: np.ndarray, idx: np.ndarray, y: np.ndarray, batch_size: int,
                         num_workers: int = 2, drop_last: bool = True) -> DataLoader:
    tf = make_train_transform(224, 3, UNIT_MEAN, UNIT_STD)
    ds = GalaxyDataset(images_256, idx, tf, labels=y[idx])
    return DataLoader(
        ds, batch_size=batch_size, shuffle=True, drop_last=drop_last,
        num_workers=num_workers, pin_memory=torch.cuda.is_available(),
        persistent_workers=False, worker_init_fn=_worker_init if num_workers > 0 else None,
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
def extract_multibranch_v7(
    net: MultiBranchZoobot,
    images_224: np.ndarray,
    idx: np.ndarray,
    branches: list[str | None],
    device: torch.device,
    batch_size: int = 64,
    use_d4: bool = True,
) -> dict[str, dict[str, np.ndarray]]:
    """Fast, bit-exact deterministic fp32 8xD4 extraction from pre-resized cv2.INTER_CUBIC 224 images."""
    net.eval()
    bank = GpuImageBank224(images_224, device)
    acc: dict[str, dict[str, list[np.ndarray]]] = {view_key(b): {} for b in branches}
    with deterministic_fp32(device):
        for bi in seq_batches(idx, batch_size):
            x = bank.batch01(bi)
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
    del bank
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {vk: {k: np.concatenate(v, 0).astype(np.float32) for k, v in d.items()} for vk, d in acc.items()}


def save_feats_v7(path: Path, feats: dict[str, dict[str, np.ndarray]], **extra: np.ndarray) -> None:
    flat = {f"{v}__{k}": a for v, d in feats.items() for k, a in d.items()}
    flat.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **flat)


def load_feats_v7(path: Path) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, np.ndarray]]:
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
