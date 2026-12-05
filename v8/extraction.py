"""Model identity, verified caches, and parallel v6 feature extraction."""
from __future__ import annotations

import argparse
import hashlib
import json
from zipfile import BadZipFile
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from safetensors import safe_open

from v6.common import load_feats_v6, save_feats_v6
from v6.ood_v6 import T_KEYS

BRANCHES = ("T", "ftd", "fdv")
KEYS = {"T": (*T_KEYS, "logits"), "ftd": ("emb_final", "emb_ctr", "logits"), "fdv": ("emb_final", "emb_ctr")}


def sha256(path: Path) -> str:
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def model_elements(path: Path) -> int:
    with safe_open(path, framework="numpy") as model:
        return sum(int(np.prod(model.get_slice(key).get_shape())) for key in model.keys())


def atomic_bytes(path: Path, value: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.partial")
    temporary.write_bytes(value)
    temporary.replace(path)


def write_json(path: Path, obj: dict) -> None:
    atomic_bytes(path, (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode())


def read_cache(path: Path, ids: np.ndarray, identity: str) -> dict | None:
    if not path.is_file():
        return None
    try:
        feats, meta = load_feats_v6(path)
        if meta["identity"].item() != identity or not np.array_equal(meta["ids"], ids):
            return None
        for branch in BRANCHES:
            for key in KEYS[branch]:
                v = feats[branch][key]
                if v.ndim != 2 or len(v) != len(ids) or not np.isfinite(v).all():
                    return None
        return feats
    except (OSError, KeyError, ValueError, EOFError, BadZipFile):
        return None


def save_cache(path: Path, feats: dict, ids: np.ndarray, identity: str) -> None:
    tmp = path.with_suffix(".partial.npz")
    save_feats_v6(tmp, feats, ids=ids, identity=np.asarray(identity))
    tmp.replace(path)


def take_features(feats: dict, rows: slice | np.ndarray) -> dict:
    return {branch: {key: value[rows] for key, value in values.items()} for branch, values in feats.items()}


def extract(
    model: Path, images: np.ndarray, ids: np.ndarray, identity: str, cache: Path, work: Path,
    log: Path, devices: tuple[str, ...],
) -> dict:
    hit = read_cache(cache, ids, identity)
    if hit is not None:
        print(f"[v8] Feature cache verified: {cache.name}", flush=True)
        return hit

    work.mkdir(parents=True, exist_ok=True)
    image_path = work / "images.npy"
    np.save(image_path, images, allow_pickle=False)
    # Use contiguous ID-aligned shards so concatenation preserves the requested order.
    boundaries = np.linspace(0, len(images), len(devices) + 1, dtype=int)
    shards = []
    with log.open("a", encoding="utf-8") as stream:
        try:
            for i, device in enumerate(devices):
                out = work / f"worker{i}.npz"
                args = [
                    sys.executable, "-m", "v8.extraction", str(model), str(image_path), str(out),
                    str(boundaries[i]), str(boundaries[i + 1]),
                ]
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=device if device != "cpu" else "", PYTHONUNBUFFERED="1")
                proc = subprocess.Popen(args, env=env, stdout=stream, stderr=subprocess.STDOUT)
                shards.append((proc, out))
            while True:
                codes = [proc.poll() for proc, _ in shards]
                if any(code not in (None, 0) for code in codes):
                    raise RuntimeError(f"Feature extraction failed (worker exits {codes}). See {log.name}.")
                if all(code == 0 for code in codes):
                    break
                time.sleep(0.3)
        finally:
            for proc, _ in shards:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
    partials = [load_feats_v6(path)[0] for _, path in shards]
    feats = {
        b: {key: np.concatenate([part[b][key] for part in partials]) for key in KEYS[b]} for b in BRANCHES
    }
    if any(not np.isfinite(v).all() for values in feats.values() for v in values.values()):
        raise ValueError("Nonfinite values in extracted v6 features")
    save_cache(cache, feats, ids, identity)
    return feats


def worker() -> None:
    import cv2
    from safetensors.torch import load_file
    import torch

    from v5.branch_net import MultiBranchZoobot
    from v6.common import extract_multibranch_alb

    parser = argparse.ArgumentParser()
    for name in ("model", "images", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("start", type=int)
    parser.add_argument("stop", type=int)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    with safe_open(args.model, framework="pt") as src:
        metadata = dict(src.metadata() or {})
    network = MultiBranchZoobot.from_export(load_file(args.model), metadata).to(device).eval()
    imgs = np.load(args.images, mmap_mode="r", allow_pickle=False)
    print(f"[extract] {device} rows {args.start}:{args.stop}", flush=True)
    features = extract_multibranch_alb(
        network, imgs, np.arange(args.start, args.stop), [None, "ftd", "fdv"],
        device, batch_size=64, num_workers=0,
    )
    save_feats_v6(args.out, {b: {k: features[b][k] for k in KEYS[b]} for b in BRANCHES})


if __name__ == "__main__":
    worker()
