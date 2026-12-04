"""Strictly per-sample inductive inference from weights/<run>/ + train_bank.safetensors -> CSV.

Compliance invariants enforced at runtime:
  1. Verifies total neural parameters across all non-bank *.safetensors <= 5,000,000.
  2. Builds covariances, subspaces, k-NN banks, and Rank-Probit calibrators strictly from
     exempt `weights/<run>/train_bank.safetensors`.
  3. Zero test-batch or test-set statistics: shuffling or subsetting test.csv produces 100%
     identical predictions and scores on every sample.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
from safetensors.torch import load_file as load_safetensors_torch
import torch
from torch.utils.data import DataLoader

from astro_features import extract_astro_batch
from config import (
    DEFAULT_CACHE_DIR,
    DEFAULT_DATA_DIR,
    DEFAULT_SUBMISSIONS_DIR,
    DEFAULT_WEIGHTS_DIR,
    KNOWN_CLASSES,
    MAX_INFERENCE_PARAMS,
    RUN_PRESETS,
    UNKNOWN_LABEL,
    get_preset,
)
from data import GalaxyDataset, get_d4_views, load_test_df, make_eval_transform, resolve_image_path, _decode_one
from models import CompactGalaxyNet
from ood_scoring import InferenceOODEngine


def verify_and_load_models(run_name: str, weights_dir: Path, device: torch.device) -> tuple[dict[str, CompactGalaxyNet], int]:
    """Load all inference neural checkpoints for `run_name` and strictly enforce <= 5,000,000 params."""
    preset = get_preset(run_name)
    run_wdir = weights_dir / run_name
    if not run_wdir.is_dir():
        raise FileNotFoundError(f"Weights directory not found: {run_wdir}")

    # Audit EVERY non-bank .safetensors file in weights/<run>/
    non_bank_files = sorted([p for p in run_wdir.glob("*.safetensors") if "bank" not in p.name.lower()])
    total_disk_params = 0
    for sf in non_bank_files:
        sd_check = load_safetensors_torch(str(sf), device="cpu")
        total_disk_params += sum(t.numel() for t in sd_check.values())
    if total_disk_params > MAX_INFERENCE_PARAMS:
        raise RuntimeError(
            f"COMPLIANCE FAILURE: non-bank .safetensors in {run_wdir} total {total_disk_params:,} > {MAX_INFERENCE_PARAMS:,}"
        )

    models: dict[str, CompactGalaxyNet] = {}
    for spec in preset.backbones:
        sf_path = run_wdir / f"{spec.name}.safetensors"
        if not sf_path.is_file():
            raise FileNotFoundError(f"Missing model checkpoint: {sf_path}")
        net = CompactGalaxyNet(
            spec=spec,
            num_classes=len(KNOWN_CLASSES),
            head_type=preset.head_type,
            sub_centers=preset.sub_centers,
            cosine_scale=preset.cosine_scale,
            pretrained=False,
            with_aux_heads=False,
        )
        sd = load_safetensors_torch(str(sf_path), device="cpu")
        net.load_inference_state_dict(sd)
        net = net.to(device).eval()
        if spec.channels_last:
            net = net.to(memory_format=torch.channels_last)
        models[spec.name] = net

    return models, total_disk_params


@torch.inference_mode()
def predict_from_images(
    run_name: str,
    images_rgb: np.ndarray,
    ids: np.ndarray,
    weights_dir: Path = DEFAULT_WEIGHTS_DIR,
    device: torch.device | None = None,
    batch_size: int = 64,
    num_workers: int = 4,
    tau_override: float | None = None,
    astro_override: np.ndarray | None = None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Strictly per-sample inductive inference on an arbitrary array of RGB uint8 images."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    preset = get_preset(run_name)
    models, total_params = verify_and_load_models(run_name, weights_dir, device)
    bank_path = weights_dir / run_name / "train_bank.safetensors"
    engine = InferenceOODEngine(bank_path)

    # Strictly per-image 40-D classical astrophysical features
    astro = astro_override if astro_override is not None else extract_astro_batch(images_rgb, num_threads=8)

    # Strictly deterministic fp32 inference so predictions & scores are invariant to batch size/shuffling
    if device.type == "cuda":
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    idx_all = np.arange(len(images_rgb), dtype=np.int64)

    per_model_outputs: dict[str, dict[str, np.ndarray]] = {}
    for spec in preset.backbones:
        net = models[spec.name]
        ev_tf = make_eval_transform(spec.img_size, spec.mean, spec.std, preset.use_asinh_6ch, preset.asinh_alpha)
        ds = GalaxyDataset(images_rgb, idx_all, ev_tf, ids=ids)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))
        efs, ems, lgs = [], [], []
        for imgs, _ in loader:
            imgs = imgs.to(device, non_blocking=True)
            if spec.channels_last:
                imgs = imgs.to(memory_format=torch.channels_last)
            views = get_d4_views(imgs)
            ef_s = em_s = lg_s = None
            for v in views:
                if spec.channels_last:
                    v = v.contiguous(memory_format=torch.channels_last)
                ef, em, lg = net.forward_multilayer(v)
                ef_f, em_f, lg_f = ef.float(), em.float(), lg.float()
                ef_s = ef_f if ef_s is None else (ef_s + ef_f)
                em_s = em_f if em_s is None else (em_s + em_f)
                lg_s = lg_f if lg_s is None else (lg_s + lg_f)
            assert ef_s is not None and em_s is not None and lg_s is not None
            efs.append((ef_s * 0.125).cpu().numpy())
            ems.append((em_s * 0.125).cpu().numpy())
            lgs.append((lg_s * 0.125).cpu().numpy())
        per_model_outputs[spec.name] = {
            "emb_final": np.concatenate(efs, 0).astype(np.float32),
            "emb_mid": np.concatenate(ems, 0).astype(np.float32),
            "logits": np.concatenate(lgs, 0).astype(np.float32),
        }

    pred_cls, fused_scores, is_unk = engine.score_batch(per_model_outputs, astro, tau_override=tau_override)
    labels = [UNKNOWN_LABEL if bool(u) else KNOWN_CLASSES[int(c)] for c, u in zip(pred_cls, is_unk)]
    df = pd.DataFrame({"id": ids.astype(str), "label": labels})
    return df, fused_scores, pred_cls


def load_test_images_for_df(test_df: pd.DataFrame, test_dir: Path, cache_dir: Path | None = None) -> np.ndarray:
    """Load RGB uint8 images matching the exact ID order in `test_df`."""
    ids = np.asarray(test_df["id"].astype(str).tolist(), dtype=str)
    if cache_dir is not None:
        npy_p = cache_dir / "_decoded_images" / "test_images.npy"
        ids_p = cache_dir / "_decoded_images" / "test_ids.npy"
        if npy_p.is_file() and ids_p.is_file():
            c_ids = np.load(ids_p, allow_pickle=False)
            c_imgs = np.load(npy_p, mmap_mode="r")
            if len(c_ids) == len(ids) and np.array_equal(c_ids, ids):
                return np.asarray(c_imgs)
            # Support arbitrary shuffled or subsetted test_df cleanly via ID map!
            pos = {str(k): i for i, k in enumerate(c_ids)}
            if all(k in pos for k in ids):
                return np.asarray(c_imgs[[pos[k] for k in ids]])

    return np.stack([_decode_one(resolve_image_path(test_dir, k)) for k in ids], axis=0)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Strictly per-sample inductive inference -> submission CSV.")
    p.add_argument("--run", type=str, required=True, choices=list(RUN_PRESETS.keys()))
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--test-csv", type=Path, default=None)
    p.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS_DIR)
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--tau", type=float, default=None, help="Optional explicit threshold override.")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    return p.parse_args()


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    test_df = pd.read_csv(args.test_csv) if args.test_csv is not None else load_test_df(args.data_dir)
    ids = np.asarray(test_df["id"].astype(str).tolist(), dtype=str)
    images = load_test_images_for_df(test_df, args.data_dir / "test", cache_dir=args.cache_dir)

    df_out, fused, _ = predict_from_images(
        run_name=args.run,
        images_rgb=images,
        ids=ids,
        weights_dir=args.weights_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        tau_override=args.tau,
    )
    out_path = args.out or (DEFAULT_SUBMISSIONS_DIR / f"{args.run}_submission.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_path, index=False)

    print(f"\n[predict:{args.run}] Saved {out_path} (N={len(df_out)}) in {time.perf_counter()-t0:.1f}s")
    vc = df_out["label"].value_counts()
    for lbl in list(KNOWN_CLASSES) + [UNKNOWN_LABEL]:
        cnt = int(vc.get(lbl, 0))
        print(f"  {lbl:8s}: {cnt:4d} ({cnt / len(df_out) * 100:5.2f}%)")


if __name__ == "__main__":
    main()
