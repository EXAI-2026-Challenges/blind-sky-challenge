"""Strictly per-sample inductive deterministic fp32 inference for Zoobot V2 solo OR Zoobot + Micro-6ch Hybrid.

Compliance invariants enforced at runtime:
  1. Verifies total tensor elements across ALL non-bank *.safetensors <= 5,000,000.
  2. `model.eval()` ALWAYS (critical for EfficientNet-B0 & MobileNetV2 BatchNorm layers).
  3. Deterministic fp32 (`allow_tf32=False`, `cudnn.deterministic=True`, `matmul_precision='highest'`).
  4. Rebuilds all covariances, PCA bases, and Rank-Probit calibrators strictly from exempt
     `weights/<run>/train_bank.safetensors` (zero test-set statistics).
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
    UNKNOWN_LABEL,
)
from data import GalaxyDataset, decode_one, get_d4_views, load_test_df, make_eval_transform, resolve_image_path
from models import BaseCompactNet, build_model
from ood_scoring import InferenceOODEngine


def verify_and_load_run(run_name: str, weights_dir: Path, device: torch.device) -> tuple[dict[str, BaseCompactNet], InferenceOODEngine, int]:
    """Audit ALL non-bank .safetensors in weights/<run>/ against <=5M cap, load models & OOD engine."""
    run_wdir = weights_dir / run_name
    if not run_wdir.is_dir():
        raise FileNotFoundError(f"Weights directory not found: {run_wdir}")

    non_bank_files = sorted([p for p in run_wdir.glob("*.safetensors") if "bank" not in p.name.lower()])
    if not non_bank_files:
        raise FileNotFoundError(f"No model .safetensors found in {run_wdir}")

    total_elements = 0
    for sf in non_bank_files:
        sd_chk = load_safetensors_torch(str(sf), device="cpu")
        total_elements += sum(t.numel() for t in sd_chk.values())
    if total_elements > MAX_INFERENCE_PARAMS:
        raise RuntimeError(
            f"COMPLIANCE FAILURE: non-bank .safetensors in {run_wdir} total {total_elements:,} > {MAX_INFERENCE_PARAMS:,}"
        )

    engine = InferenceOODEngine(run_wdir / "train_bank.safetensors")
    models: dict[str, BaseCompactNet] = {}
    for mk in engine.model_keys:
        fn = engine.model_meta[mk]["filename"]
        sf_path = run_wdir / fn
        if not sf_path.is_file():
            raise FileNotFoundError(f"Missing model checkpoint {sf_path}")
        net = build_model(mk, num_classes=len(KNOWN_CLASSES), pretrained=False, with_aux_physics=False)
        sd = load_safetensors_torch(str(sf_path), device="cpu")
        net.load_inference_state_dict(sd)
        models[mk] = net.to(device).eval()  # model.eval() ALWAYS!

    return models, engine, total_elements


@torch.inference_mode()
def extract_d4_fp32(
    model: BaseCompactNet,
    loader: DataLoader,
    device: torch.device,
    use_d4: bool = True,
) -> dict[str, np.ndarray]:
    """Deterministic fp32 8xD4 multi-feature extraction returning (emb_final, emb_ctr, logits)."""
    model.eval()
    prev_tf32_m = torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else False
    prev_tf32_c = torch.backends.cudnn.allow_tf32 if device.type == "cuda" else False
    prev_bench = torch.backends.cudnn.benchmark if device.type == "cuda" else False
    if device.type == "cuda":
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    efs, ecs, lgs, ys = [], [], [], []
    try:
        for batch in loader:
            imgs = batch[0].to(device, non_blocking=True)
            if len(batch) == 3:
                ys.append(batch[1].numpy())
            if use_d4:
                views = get_d4_views(imgs)
                ef_s = ec_s = lg_s = None
                for v in views:
                    ef, ec, lg = model.forward_multilayer(v)
                    ef_f, ec_f, lg_f = ef.float(), ec.float(), lg.float()
                    ef_s = ef_f if ef_s is None else (ef_s + ef_f)
                    ec_s = ec_f if ec_s is None else (ec_s + ec_f)
                    lg_s = lg_f if lg_s is None else (lg_s + lg_f)
                assert ef_s is not None and ec_s is not None and lg_s is not None
                efs.append((ef_s * 0.125).cpu().numpy())
                ecs.append((ec_s * 0.125).cpu().numpy())
                lgs.append((lg_s * 0.125).cpu().numpy())
            else:
                ef, ec, lg = model.forward_multilayer(imgs)
                efs.append(ef.float().cpu().numpy())
                ecs.append(ec.float().cpu().numpy())
                lgs.append(lg.float().cpu().numpy())
    finally:
        if device.type == "cuda":
            torch.set_float32_matmul_precision("high")
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32_m
            torch.backends.cudnn.allow_tf32 = prev_tf32_c
            torch.backends.cudnn.benchmark = prev_bench
            torch.backends.cudnn.deterministic = False

    out = {
        "emb_final": np.concatenate(efs, 0).astype(np.float32),
        "emb_ctr": np.concatenate(ecs, 0).astype(np.float32),
        "logits": np.concatenate(lgs, 0).astype(np.float32),
    }
    if ys:
        out["labels"] = np.concatenate(ys, 0).astype(np.int64)
    return out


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
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict[str, dict[str, np.ndarray]]]:
    """Strictly per-sample inductive inference on arbitrary RGB uint8 images (supports 1 or 2 models)."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    models, engine, _ = verify_and_load_run(run_name, weights_dir, device)
    astro = astro_override if astro_override is not None else extract_astro_batch(images_rgb, num_threads=8)
    idx_all = np.arange(len(images_rgb), dtype=np.int64)

    per_model_outputs: dict[str, dict[str, np.ndarray]] = {}
    for mk in engine.model_keys:
        mm = engine.model_meta[mk]
        ev_tf = make_eval_transform(mm["img_size"], mm["in_chans"], mm["mean"], mm["std"], mm["asinh_alpha"])
        ds = GalaxyDataset(images_rgb, idx_all, ev_tf, ids=ids)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))
        per_model_outputs[mk] = extract_d4_fp32(models[mk], loader, device, use_d4=True)

    pred_cls, fused_scores, is_unk = engine.score_batch(per_model_outputs, astro, tau_override=tau_override)
    labels = [UNKNOWN_LABEL if bool(u) else KNOWN_CLASSES[int(c)] for c, u in zip(pred_cls, is_unk)]
    df = pd.DataFrame({"id": ids.astype(str), "label": labels})
    return df, fused_scores, pred_cls, per_model_outputs


def load_test_images_for_df(test_df: pd.DataFrame, test_dir: Path, cache_dir: Path | None = None) -> np.ndarray:
    ids = np.asarray(test_df["id"].astype(str).tolist(), dtype=str)
    if cache_dir is not None:
        npy_p = cache_dir / "_decoded_images" / "test_images.npy"
        ids_p = cache_dir / "_decoded_images" / "test_ids.npy"
        if npy_p.is_file() and ids_p.is_file():
            c_ids = np.load(ids_p, allow_pickle=False)
            c_imgs = np.load(npy_p, mmap_mode="r")
            if len(c_ids) == len(ids) and np.array_equal(c_ids, ids):
                return np.asarray(c_imgs)
            pos = {str(k): i for i, k in enumerate(c_ids)}
            if all(k in pos for k in ids):
                return np.asarray(c_imgs[[pos[k] for k in ids]])
    return np.stack([decode_one(resolve_image_path(test_dir, k)) for k in ids], axis=0)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Strictly per-sample inductive v2_norm5 inference -> CSV.")
    p.add_argument("--run", type=str, required=True, help="Run dir under weights/ (zoobot_v2_solo or zoobot_v2_hybrid).")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--test-csv", type=Path, default=None)
    p.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS_DIR)
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--tau", type=float, default=None)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    return p.parse_args()


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    test_df = pd.read_csv(args.test_csv) if args.test_csv is not None else load_test_df(args.data_dir)
    ids = np.asarray(test_df["id"].astype(str).tolist(), dtype=str)
    images = load_test_images_for_df(test_df, args.data_dir / "test", cache_dir=args.cache_dir)

    df_out, _, _, _ = predict_from_images(
        run_name=args.run, images_rgb=images, ids=ids, weights_dir=args.weights_dir,
        batch_size=args.batch_size, num_workers=args.num_workers, tau_override=args.tau,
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
