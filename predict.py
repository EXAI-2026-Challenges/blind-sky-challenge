"""Plan B Strictly Per-Sample Inductive Deterministic fp32 Inference (<= 5,000,000 Compliance Enforced)."""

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
from models import Gal10FemtoNet
from ood_scoring import Gal10OODEngine


def verify_and_load_run(run_name: str, weights_dir: Path, device: torch.device) -> tuple[Gal10FemtoNet, Gal10OODEngine, int]:
    """Audit ALL non-bank .safetensors in weights/<run>/ against <=5M cap, load model & OOD engine."""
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

    engine = Gal10OODEngine(run_wdir / "train_bank.safetensors")
    sf_path = run_wdir / engine.model_filename
    if not sf_path.is_file():
        raise FileNotFoundError(f"Missing model checkpoint {sf_path}")

    net = Gal10FemtoNet(num_classes=len(KNOWN_CLASSES), load_base=False)
    sd = load_safetensors_torch(str(sf_path), device="cpu")
    net.load_inference_state_dict(sd)
    return net.to(device).eval(), engine, total_elements


@torch.inference_mode()
def extract_d4_fp32(
    model: Gal10FemtoNet,
    loader: DataLoader,
    device: torch.device,
    use_d4: bool = True,
) -> dict[str, np.ndarray]:
    """Deterministic fp32 8xD4 extraction returning (emb_final [384], emb_ctr [384], logits_10 [10], logits_5 [5])."""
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

    efs, ecs, l10s, l5s, ys = [], [], [], [], []
    try:
        for batch in loader:
            imgs = batch[0].to(device, non_blocking=True)
            if len(batch) == 3:
                ys.append(batch[1].numpy())
            if use_d4:
                views = get_d4_views(imgs)
                ef_s = ec_s = l10_s = l5_s = None
                for v in views:
                    ef, ec, l10, l5 = model.forward_all(v)
                    ef_f, ec_f, l10_f, l5_f = ef.float(), ec.float(), l10.float(), l5.float()
                    ef_s = ef_f if ef_s is None else (ef_s + ef_f)
                    ec_s = ec_f if ec_s is None else (ec_s + ec_f)
                    l10_s = l10_f if l10_s is None else (l10_s + l10_f)
                    l5_s = l5_f if l5_s is None else (l5_s + l5_f)
                assert ef_s is not None and ec_s is not None and l10_s is not None and l5_s is not None
                efs.append((ef_s * 0.125).cpu().numpy())
                ecs.append((ec_s * 0.125).cpu().numpy())
                l10s.append((l10_s * 0.125).cpu().numpy())
                l5s.append((l5_s * 0.125).cpu().numpy())
            else:
                ef, ec, l10, l5 = model.forward_all(imgs)
                efs.append(ef.float().cpu().numpy())
                ecs.append(ec.float().cpu().numpy())
                l10s.append(l10.float().cpu().numpy())
                l5s.append(l5.float().cpu().numpy())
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
        "logits_10": np.concatenate(l10s, 0).astype(np.float32),
        "logits_5": np.concatenate(l5s, 0).astype(np.float32),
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
    fusion_name: str | None = None,
    tau_override: float | None = None,
    astro_override: np.ndarray | None = None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Strictly per-sample inductive inference on arbitrary RGB uint8 images."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, engine, _ = verify_and_load_run(run_name, weights_dir, device)
    astro = astro_override if astro_override is not None else extract_astro_batch(images_rgb, num_threads=8)
    idx_all = np.arange(len(images_rgb), dtype=np.int64)

    ev_tf = make_eval_transform(
        engine.img_size, 3, engine.mean, engine.std, center_crop=engine.center_crop
    )
    ds = GalaxyDataset(images_rgb, idx_all, ev_tf, ids=ids)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))
    ext = extract_d4_fp32(model, loader, device, use_d4=True)

    fn = fusion_name if fusion_name is not None else engine.default_fusion
    pred_cls, scores, _, fusions = engine.score_batch(ext, astro, fusion_name=fn)
    tau = float(engine.taus[fn]) if tau_override is None else float(tau_override)
    labels = [UNKNOWN_LABEL if float(s) > tau else KNOWN_CLASSES[int(c)] for c, s in zip(pred_cls, scores)]
    sub = pd.DataFrame({"id": np.asarray(ids, dtype=str), "label": labels})
    return sub, scores, pred_cls, ext, fusions


def load_test_images_for_df(test_df: pd.DataFrame, image_dir: Path, cache_dir: Path | None = None) -> np.ndarray:
    if cache_dir is not None:
        img_p = cache_dir / "_decoded_images" / "test_images.npy"
        id_p = cache_dir / "_decoded_images" / "test_ids.npy"
        if img_p.is_file() and id_p.is_file():
            cached_ids = np.load(id_p, allow_pickle=False)
            want_ids = np.asarray(test_df["id"].astype(str).tolist(), dtype=str)
            if len(cached_ids) == len(want_ids) and np.array_equal(cached_ids, want_ids):
                return np.load(img_p, mmap_mode="r")
    ids = test_df["id"].astype(str).tolist()
    out = np.empty((len(ids), 256, 256, 3), dtype=np.uint8)
    for i, img_id in enumerate(ids):
        out[i] = decode_one(resolve_image_path(image_dir, img_id))
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Strictly inductive deterministic fp32 Plan B predictor (<=5M).")
    p.add_argument("--run", type=str, required=True)
    p.add_argument("--fusion", type=str, default=None)
    p.add_argument("--tau", type=float, default=None)
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS_DIR)
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--out", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    test_df = load_test_df(args.data_dir)
    test_ids = np.asarray(test_df["id"].astype(str).tolist(), dtype=str)
    test_images = load_test_images_for_df(test_df, args.data_dir / "test", cache_dir=args.cache_dir)
    sub, _, _, _, _ = predict_from_images(
        run_name=args.run,
        images_rgb=test_images,
        ids=test_ids,
        weights_dir=args.weights_dir,
        fusion_name=args.fusion,
        tau_override=args.tau,
    )
    out_p = args.out if args.out is not None else (DEFAULT_SUBMISSIONS_DIR / f"{args.run}_submission.csv")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out_p, index=False)
    print(f"[predict] Wrote {out_p} ({len(sub)} rows) in {time.perf_counter()-t0:.1f}s | counts={sub['label'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
