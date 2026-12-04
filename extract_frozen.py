"""Zero-training Frozen Giant 8-view D4 multi-layer feature extractor (v3).

Extracts 8-view D4-averaged `emb_final` and `emb_mid` on all 10k train + 5,358 test images
for uncollapsed pretrained foundation backbones (`frozen_dinov2_reg4_large`, `frozen_siglip_so400m`).

Example:
  python extract_frozen.py --out-dir cache/v3/frozen
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

_HF_HUB_DIR = Path(__file__).resolve().parent / "cache" / "_hf_cache" / "hub"
if _HF_HUB_DIR.is_dir() and any(_HF_HUB_DIR.iterdir()):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
from torch.utils.data import DataLoader

from osr.augmentations import get_val_transform
from osr.config import (
    DEFAULT_CACHE_DIR,
    DEFAULT_DATA_DIR,
    DEFAULT_FROZEN_MODELS,
    FROZEN_REGISTRY,
    get_model_spec,
)
from osr.data import CachedGalaxyDataset, get_or_build_image_cache, load_test_df, load_train_df
from osr.models import GalaxyBackbone
from osr.trainer import extract_multilayer_d4, setup_hardware_speed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract 8-view D4 multi-layer features from frozen giant backbones.")
    p.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_FROZEN_MODELS),
        choices=list(FROZEN_REGISTRY.keys()),
    )
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_CACHE_DIR / "v3" / "frozen")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    device = setup_hardware_speed()
    use_amp = bool((not args.no_amp) and device.type == "cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    print(f"[frozen] Device={device} | Models={args.models} | AMP={amp_dtype if use_amp else 'fp32'}", flush=True)
    train_df = load_train_df(args.data_dir)
    test_df = load_test_df(args.data_dir)
    train_images = get_or_build_image_cache(train_df, args.data_dir / "train", "train", cache_root=args.cache_dir)
    test_images = get_or_build_image_cache(test_df, args.data_dir / "test", "test", cache_root=args.cache_dir)
    train_ids = np.asarray(train_df["id"].astype(str).tolist(), dtype=str)
    test_ids = np.asarray(test_df["id"].astype(str).tolist(), dtype=str)

    dl_common = dict(
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )

    for mname in args.models:
        out_dir = args.out_dir / mname
        if args.resume and (out_dir / "artifacts.npz").is_file():
            print(f"[frozen] Skipping existing {out_dir}", flush=True)
            continue

        tm0 = time.perf_counter()
        spec = get_model_spec(mname)
        print(f"\n=== [frozen:{mname}] {spec.timm_name} | img={spec.img_size} | 8-view D4 ===", flush=True)
        val_tf = get_val_transform(
            img_size=spec.img_size, mean=spec.mean, std=spec.std, preprocess="rgb"
        )
        tr_ds = CachedGalaxyDataset(train_images, np.arange(len(train_images)), val_tf, ids=train_ids)
        te_ds = CachedGalaxyDataset(test_images, np.arange(len(test_images)), val_tf, ids=test_ids)
        tr_loader = DataLoader(tr_ds, **dl_common)
        te_loader = DataLoader(te_ds, **dl_common)

        model = GalaxyBackbone(spec=spec, num_classes=0, pretrained=True, frozen_extractor=True).to(device)
        model.eval()

        tr_ext = extract_multilayer_d4(
            model, tr_loader, device, use_d4_tta=True, use_amp=use_amp, amp_dtype=amp_dtype, channels_last=False
        )
        te_ext = extract_multilayer_d4(
            model, te_loader, device, use_d4_tta=True, use_amp=use_amp, amp_dtype=amp_dtype, channels_last=False
        )

        out_dir.mkdir(parents=True, exist_ok=True)
        artifacts = {
            "train_emb_final": tr_ext["emb_final"],
            "train_emb_mid": tr_ext["emb_mid"],
            "train_ids": train_ids,
            "test_emb_final": te_ext["emb_final"],
            "test_emb_mid": te_ext["emb_mid"],
            "test_ids": test_ids,
        }
        np.savez(out_dir / "artifacts.npz", **artifacts)
        dt = time.perf_counter() - tm0
        size_mb = (out_dir / "artifacts.npz").stat().st_size / (1024 * 1024)
        meta = {
            "model_name": mname,
            "timm_name": spec.timm_name,
            "img_size": spec.img_size,
            "dim_final": int(tr_ext["emb_final"].shape[1]),
            "dim_mid": int(tr_ext["emb_mid"].shape[1]),
            "elapsed_sec": dt,
            "size_mb": size_mb,
        }
        with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        print(
            f"  [frozen:{mname}] Saved {out_dir / 'artifacts.npz'} ({size_mb:.1f} MB) | "
            f"final={meta['dim_final']}d, mid={meta['dim_mid']}d in {dt:.1f}s",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    print(f"\n[frozen] All done in {(time.perf_counter() - t0) / 60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
