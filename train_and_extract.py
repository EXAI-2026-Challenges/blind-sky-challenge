"""Stage 1 CLI (v3): High-speed LP-FT + LLRD + EMA + SupCon + ViPER & 8-view D4 multi-layer caching.

Examples:
  # Fast Multi-Backbone 5-Fold LOCO CV (8 FT epochs)
  python train_and_extract.py --run-name v3_loco --mode loco \
      --models dinov2_reg4_base convnextv2_tiny convnextv2_tiny_asinh siglip_256 \
      --lp-epochs 1 --epochs 8 --resume

  # Full 5-Fold Stratified CV training for v3 roster
  python train_and_extract.py --run-name v3 --mode kfold --n-splits 5 \
      --models dinov2_reg4_base convnextv2_base eva02_base siglip_256 convnextv2_tiny_asinh \
      --lp-epochs 2 --epochs 12 --resume
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

# Auto-enable offline HF cache mode unless explicitly disabled
_HF_HUB_DIR = Path(__file__).resolve().parent / "cache" / "_hf_cache" / "hub"
if _HF_HUB_DIR.is_dir() and any(_HF_HUB_DIR.iterdir()):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch

from osr.config import (
    CLASS_TO_IDX,
    DEFAULT_CACHE_DIR,
    DEFAULT_DATA_DIR,
    DEFAULT_MODELS,
    KNOWN_CLASSES,
    MODEL_REGISTRY,
    TrainConfig,
    get_model_spec,
)
from osr.data import (
    build_holdout_split,
    build_kfold_splits,
    build_loco_splits,
    get_or_build_image_cache,
    load_test_df,
    load_train_df,
)
from osr.trainer import setup_hardware_speed, train_and_extract_single


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 1 (v3): Train backbones & cache multi-layer 8-view D4 embeddings.")
    p.add_argument("--run-name", type=str, required=True, help="Run directory name under cache/.")
    p.add_argument("--mode", choices=["holdout", "kfold", "loco"], default="kfold")
    p.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
        choices=list(MODEL_REGISTRY.keys()),
        help="Backbone(s) to train and extract.",
    )
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--preprocess", choices=["rgb", "asinh"], default=None, help="Override per-model default preprocess.")
    p.add_argument("--asinh-alpha", type=float, default=None, help="Override per-model default asinh alpha.")
    p.add_argument("--lp-epochs", type=int, default=2)
    p.add_argument("--epochs", type=int, default=12, help="Stage B fine-tune epochs.")
    p.add_argument("--warmup-epochs", type=int, default=1)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--supcon-weight", type=float, default=0.15)
    p.add_argument("--supcon-temp", type=float, default=0.10)
    p.add_argument("--ema-decay", type=float, default=0.997)
    p.add_argument("--no-ema", action="store_true")
    p.add_argument("--viper", dest="use_viper", action="store_true", default=None)
    p.add_argument("--no-viper", dest="use_viper", action="store_false")
    p.add_argument("--viper-prob", type=float, default=0.25)
    p.add_argument("--viper-weight", type=float, default=0.10)
    p.add_argument("--artifact-aug-p", type=float, default=0.15)
    p.add_argument("--val-ratio", type=float, default=0.10)
    p.add_argument("--loco-val-ratio", type=float, default=0.20)
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--folds", type=int, nargs="*", default=None, help="Optional subset of fold indices.")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--no-train-tta", action="store_true", help="Extract train_emb with 1 view instead of 8-view D4.")
    p.add_argument("--resume", action="store_true", help="Skip folds whose artifacts.npz already exist.")
    return p.parse_args()


def _save_bundle(out_dir: Path, artifacts: dict[str, np.ndarray], meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "artifacts.npz", **artifacts)
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    size_mb = (out_dir / "artifacts.npz").stat().st_size / (1024 * 1024)
    print(f"  Saved cache -> {out_dir / 'artifacts.npz'} ({size_mb:.1f} MB)", flush=True)


def _make_cfg(args: argparse.Namespace, seed: int) -> TrainConfig:
    return TrainConfig(
        lp_epochs=args.lp_epochs,
        ft_epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        label_smoothing=args.label_smoothing,
        supcon_weight=args.supcon_weight,
        supcon_temp=args.supcon_temp,
        ema_decay=args.ema_decay,
        use_ema=not args.no_ema,
        use_viper=args.use_viper,
        viper_prob=args.viper_prob,
        viper_weight=args.viper_weight,
        preprocess=args.preprocess,
        asinh_alpha=args.asinh_alpha,
        artifact_aug_p=args.artifact_aug_p,
        val_ratio=args.val_ratio,
        loco_val_ratio=args.loco_val_ratio,
        num_workers=args.num_workers,
        seed=seed,
        amp=not args.no_amp,
        compile_model=args.compile,
        eval_batch_size=args.eval_batch_size,
        batch_size_override=args.batch_size,
        lr_override=args.lr,
    )


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    device = setup_hardware_speed()
    train_tta_extract = not args.no_train_tta
    print(
        f"[stage1:v3] Device={device} | Mode={args.mode} | Models={args.models} | "
        f"LP={args.lp_epochs} FT={args.epochs} | SupCon={args.supcon_weight} | TrainD4={train_tta_extract}",
        flush=True,
    )

    train_df = load_train_df(args.data_dir)
    train_images = get_or_build_image_cache(
        train_df, args.data_dir / "train", split_name="train", cache_root=args.cache_dir
    )

    test_images = None
    test_ids = None
    if args.mode in ("holdout", "kfold"):
        test_df = load_test_df(args.data_dir)
        test_images = get_or_build_image_cache(
            test_df, args.data_dir / "test", split_name="test", cache_root=args.cache_dir
        )
        test_ids = np.asarray(test_df["id"].astype(str).tolist(), dtype=str)

    run_root = args.cache_dir / args.run_name
    run_root.mkdir(parents=True, exist_ok=True)

    for model_name in args.models:
        spec = get_model_spec(model_name)
        model_root = run_root / model_name

        if args.mode == "holdout":
            if args.resume and (model_root / "artifacts.npz").is_file():
                print(f"[stage1:v3] Skipping existing {model_root}", flush=True)
                continue
            tr_idx, va_idx = build_holdout_split(train_df, val_ratio=args.val_ratio, seed=args.seed)
            all_y = train_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
            artifacts, meta = train_and_extract_single(
                spec=spec,
                train_images=train_images,
                train_idx=tr_idx,
                train_labels=all_y[tr_idx],
                val_idx=va_idx,
                val_labels=all_y[va_idx],
                num_classes=len(KNOWN_CLASSES),
                config=_make_cfg(args, args.seed),
                device=device,
                test_images=test_images,
                test_ids=test_ids,
                train_tta_extract=train_tta_extract,
                tag=f"{model_name}:holdout",
            )
            meta["mode"] = "holdout"
            meta["known_classes"] = list(KNOWN_CLASSES)
            _save_bundle(model_root, artifacts, meta)
            torch.cuda.empty_cache()

        elif args.mode == "kfold":
            splits = build_kfold_splits(train_df, n_splits=args.n_splits, seed=args.seed)
            all_y = train_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
            selected = [sp for sp in splits if args.folds is None or sp["fold"] in args.folds]
            done_times: list[float] = []
            for idx_i, sp in enumerate(selected):
                fold = sp["fold"]
                out_dir = model_root / f"fold_{fold}"
                if args.resume and (out_dir / "artifacts.npz").is_file():
                    print(f"[stage1:v3] Skipping existing {out_dir}", flush=True)
                    continue
                tf0 = time.perf_counter()
                artifacts, meta = train_and_extract_single(
                    spec=spec,
                    train_images=train_images,
                    train_idx=sp["train_idx"],
                    train_labels=all_y[sp["train_idx"]],
                    val_idx=sp["val_idx"],
                    val_labels=all_y[sp["val_idx"]],
                    num_classes=len(KNOWN_CLASSES),
                    config=_make_cfg(args, args.seed + fold),
                    device=device,
                    test_images=test_images,
                    test_ids=test_ids,
                    train_tta_extract=train_tta_extract,
                    tag=f"{model_name}:f{fold}",
                )
                meta["mode"] = "kfold"
                meta["fold"] = fold
                meta["known_classes"] = list(KNOWN_CLASSES)
                _save_bundle(out_dir, artifacts, meta)
                torch.cuda.empty_cache()
                dt_fold = time.perf_counter() - tf0
                done_times.append(dt_fold)
                rem = len(selected) - (idx_i + 1)
                if rem > 0:
                    eta_min = (float(np.mean(done_times)) * rem) / 60.0
                    print(
                        f"  [budget-guard] {model_name}: fold {fold} took {dt_fold/60.0:.2f} min | "
                        f"remaining {rem} fold(s) ETA ~ {eta_min:.1f} min",
                        flush=True,
                    )

        elif args.mode == "loco":
            splits = build_loco_splits(train_df, val_ratio=args.loco_val_ratio, seed=args.seed)
            labels_str = train_df["label"].to_numpy()
            selected = [sp for sp in splits if args.folds is None or sp["fold"] in args.folds]
            done_times = []
            for idx_i, sp in enumerate(selected):
                fold = sp["fold"]
                ood_cls = sp["ood_class"]
                out_dir = model_root / f"loco_fold_{fold}_{ood_cls}"
                if args.resume and (out_dir / "artifacts.npz").is_file():
                    print(f"[stage1:v3] Skipping existing {out_dir}", flush=True)
                    continue
                known_cls = sp["known_classes"]
                c2i = {c: i for i, c in enumerate(known_cls)}
                tr_y = np.array([c2i[c] for c in labels_str[sp["train_idx"]]], dtype=np.int64)
                va_y = np.array([c2i[c] for c in labels_str[sp["val_id_idx"]]], dtype=np.int64)

                tf0 = time.perf_counter()
                artifacts, meta = train_and_extract_single(
                    spec=spec,
                    train_images=train_images,
                    train_idx=sp["train_idx"],
                    train_labels=tr_y,
                    val_idx=sp["val_id_idx"],
                    val_labels=va_y,
                    num_classes=len(known_cls),
                    config=_make_cfg(args, args.seed + fold),
                    device=device,
                    ood_idx=sp["val_ood_idx"],
                    train_tta_extract=train_tta_extract,
                    tag=f"{model_name}:loco_f{fold}_{ood_cls}",
                )
                meta["mode"] = "loco"
                meta["fold"] = fold
                meta["ood_class"] = ood_cls
                meta["known_classes"] = known_cls
                _save_bundle(out_dir, artifacts, meta)
                torch.cuda.empty_cache()
                dt_fold = time.perf_counter() - tf0
                done_times.append(dt_fold)
                rem = len(selected) - (idx_i + 1)
                if rem > 0:
                    eta_min = (float(np.mean(done_times)) * rem) / 60.0
                    print(
                        f"  [budget-guard] {model_name} LOCO: fold {fold} took {dt_fold/60.0:.2f} min | "
                        f"remaining {rem} fold(s) ETA ~ {eta_min:.1f} min",
                        flush=True,
                    )

    print(f"\n[stage1:v3] All done in {(time.perf_counter() - t0) / 60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
