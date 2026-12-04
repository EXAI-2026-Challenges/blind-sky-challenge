"""Strictly Per-Sample Inductive Deterministic fp32 Inference for Phase 1 (4.056M) & Phase 2 (4.746M <= 5M)."""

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
    UNIT_MEAN,
    UNIT_STD,
    UNKNOWN_LABEL,
)
from data import GalaxyDataset, decode_one, get_d4_views, load_test_df, make_eval_transform, resolve_image_path
from models import Zoobot5FoldLoRANet, ZoobotMultiStageNet
from ood_scoring import V4InferenceEngine

_SPATIAL_KEYS: tuple[str, ...] = ("emb_final", "emb_ctr", "hd_r1_std", "hd_a180_ch", "b5_r1", "b5_r1_std", "b5_r2_std")


def verify_and_load_run(
    run_name: str, weights_dir: Path, device: torch.device
) -> tuple[ZoobotMultiStageNet | Zoobot5FoldLoRANet, V4InferenceEngine, int]:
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

    engine = V4InferenceEngine(run_wdir / "train_bank.safetensors")
    sf_path = run_wdir / engine.model_filename
    if not sf_path.is_file():
        raise FileNotFoundError(f"Missing model checkpoint {sf_path}")

    sd = load_safetensors_torch(str(sf_path), device="cpu")
    if engine.is_dual:
        net: ZoobotMultiStageNet | Zoobot5FoldLoRANet = Zoobot5FoldLoRANet(
            num_classes=len(KNOWN_CLASSES), num_folds=5, rank=4, alpha=8.0, pretrained=False
        )
    else:
        net = ZoobotMultiStageNet(num_classes=len(KNOWN_CLASSES), pretrained=False)
    net.load_inference_state_dict(sd)
    return net.to(device).eval(), engine, total_elements


def _enter_deterministic_fp32(device: torch.device) -> tuple[bool, bool, bool]:
    prev = (
        torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else False,
        torch.backends.cudnn.allow_tf32 if device.type == "cuda" else False,
        torch.backends.cudnn.benchmark if device.type == "cuda" else False,
    )
    if device.type == "cuda":
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    return prev


def _exit_deterministic_fp32(device: torch.device, prev: tuple[bool, bool, bool]) -> None:
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = prev[0]
        torch.backends.cudnn.allow_tf32 = prev[1]
        torch.backends.cudnn.benchmark = prev[2]
        torch.backends.cudnn.deterministic = False


@torch.inference_mode()
def extract_multistage_d4_fp32(
    model: ZoobotMultiStageNet, loader: DataLoader, device: torch.device, use_d4: bool = True
) -> dict[str, np.ndarray]:
    """Deterministic fp32 8xD4 multi-stage extraction for Phase 1 single Zoobot model."""
    model.eval()
    prev = _enter_deterministic_fp32(device)
    acc: dict[str, list[np.ndarray]] = {k: [] for k in _SPATIAL_KEYS + ("logits",)}
    ys: list[np.ndarray] = []
    try:
        for batch in loader:
            imgs = batch[0].to(device, non_blocking=True)
            if len(batch) == 3:
                ys.append(batch[1].numpy())
            views = get_d4_views(imgs) if use_d4 else [imgs]
            inv_n = 1.0 / float(len(views))
            sums: dict[str, torch.Tensor] | None = None
            for v in views:
                o = model.forward_multilayer(v)
                if sums is None:
                    sums = {k: val.float() for k, val in o.items()}
                else:
                    for k, val in o.items():
                        sums[k] = sums[k] + val.float()
            assert sums is not None
            for k in acc:
                acc[k].append((sums[k] * inv_n).cpu().numpy())
    finally:
        _exit_deterministic_fp32(device, prev)

    out = {k: np.concatenate(v, 0).astype(np.float32) for k, v in acc.items()}
    if ys:
        out["labels"] = np.concatenate(ys, 0).astype(np.int64)
    return out


@torch.inference_mode()
def extract_dual_5fold_d4_fp32(
    model: Zoobot5FoldLoRANet,
    loader: DataLoader,
    device: torch.device,
    folds_to_run: tuple[int, ...] = (0, 1, 2, 3, 4),
    include_base: bool = True,
    use_d4: bool = True,
) -> dict[str, object]:
    """Deterministic fp32 8xD4 dual-pass extraction sharing stem+blocks[0..3] across Pass 0 & folds (0.00e+00 exact!)."""
    model.eval()
    prev = _enter_deterministic_fp32(device)
    base_acc: dict[str, list[np.ndarray]] = {"emb_final": [], "emb_ctr": []}
    fold_acc: dict[int, dict[str, list[np.ndarray]]] = {
        f: {k: [] for k in _SPATIAL_KEYS + ("logits",)} for f in folds_to_run
    }
    try:
        for batch in loader:
            imgs = batch[0].to(device, non_blocking=True)
            views = get_d4_views(imgs) if use_d4 else [imgs]
            inv_n = 1.0 / float(len(views))

            b_sums: dict[str, torch.Tensor] | None = None
            f_sums: dict[int, dict[str, torch.Tensor] | None] = {f: None for f in folds_to_run}

            for v in views:
                h3 = model.forward_shared_prefix(v)
                if include_base:
                    ob = model.forward_late_from_b3(h3, fold=None)
                    if b_sums is None:
                        b_sums = {"emb_final": ob["emb_final"].float(), "emb_ctr": ob["emb_ctr"].float()}
                    else:
                        b_sums["emb_final"] = b_sums["emb_final"] + ob["emb_final"].float()
                        b_sums["emb_ctr"] = b_sums["emb_ctr"] + ob["emb_ctr"].float()
                for f in folds_to_run:
                    of = model.forward_late_from_b3(h3, fold=f)
                    if f_sums[f] is None:
                        f_sums[f] = {k: val.float() for k, val in of.items()}
                    else:
                        cur = f_sums[f]
                        assert cur is not None
                        for k, val in of.items():
                            cur[k] = cur[k] + val.float()

            if include_base:
                assert b_sums is not None
                base_acc["emb_final"].append((b_sums["emb_final"] * inv_n).cpu().numpy())
                base_acc["emb_ctr"].append((b_sums["emb_ctr"] * inv_n).cpu().numpy())
            for f in folds_to_run:
                cur = f_sums[f]
                assert cur is not None
                for k in fold_acc[f]:
                    fold_acc[f][k].append((cur[k] * inv_n).cpu().numpy())
    finally:
        _exit_deterministic_fp32(device, prev)

    res: dict[str, object] = {}
    if include_base:
        res["base"] = {k: np.concatenate(v, 0).astype(np.float32) for k, v in base_acc.items()}
    per_fold = {f: {k: np.concatenate(v, 0).astype(np.float32) for k, v in fold_acc[f].items()} for f in folds_to_run}
    res["per_fold"] = per_fold
    if len(folds_to_run) > 1:
        res["mean_feats"] = {
            k: np.mean([per_fold[f][k] for f in folds_to_run], axis=0).astype(np.float32)
            for k in _SPATIAL_KEYS
        }
        res["fold_logits"] = [per_fold[f]["logits"] for f in folds_to_run]
    return res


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
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict[str, object], dict[str, np.ndarray]]:
    """Strictly per-sample inductive inference for Phase 1 OR Phase 2."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, engine, _ = verify_and_load_run(run_name, weights_dir, device)
    astro = astro_override if astro_override is not None else extract_astro_batch(images_rgb, num_threads=8)
    idx_all = np.arange(len(images_rgb), dtype=np.int64)
    ev_tf = make_eval_transform(224, 3, UNIT_MEAN, UNIT_STD)
    loader = DataLoader(GalaxyDataset(images_rgb, idx_all, ev_tf, ids=ids), batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))

    fn = fusion_name if fusion_name is not None else engine.active_fusion
    if engine.is_dual:
        assert isinstance(model, Zoobot5FoldLoRANet)
        ext = extract_dual_5fold_d4_fp32(model, loader, device, folds_to_run=(0, 1, 2, 3, 4), include_base=True, use_d4=True)
        pred_cls, scores, _, blocks = engine.score_batch(
            ext["mean_feats"], astro, base_feats=ext["base"], fold_logits=ext["fold_logits"], fusion_name=fn
        )
    else:
        assert isinstance(model, ZoobotMultiStageNet)
        ext_s = extract_multistage_d4_fp32(model, loader, device, use_d4=True)
        ext = {"single": ext_s}
        pred_cls, scores, _, blocks = engine.score_batch(ext_s, astro, fusion_name=fn)

    tau = float(engine.taus.get(fn, engine.tau)) if tau_override is None else float(tau_override)
    labels = [UNKNOWN_LABEL if float(s) > tau else KNOWN_CLASSES[int(c)] for c, s in zip(pred_cls, scores)]
    sub = pd.DataFrame({"id": np.asarray(ids, dtype=str), "label": labels})
    return sub, scores, pred_cls, ext, blocks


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
    p = argparse.ArgumentParser(description="Strictly per-sample inductive deterministic fp32 predictor (<=5M).")
    p.add_argument("--run", type=str, default="zoobot_5fold_lora")
    p.add_argument("--fusion", type=str, default=None)
    p.add_argument("--tau", type=float, default=None)
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS_DIR)
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--out", type=Path, default=DEFAULT_SUBMISSIONS_DIR / "submission.csv")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    test_df = load_test_df(args.data_dir)
    test_ids = np.asarray(test_df["id"].astype(str).tolist(), dtype=str)
    test_images = load_test_images_for_df(test_df, args.data_dir / "test", cache_dir=args.cache_dir)
    sub, _, _, _, _ = predict_from_images(
        run_name=args.run, images_rgb=test_images, ids=test_ids,
        weights_dir=args.weights_dir, fusion_name=args.fusion, tau_override=args.tau,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(args.out, index=False)
    print(f"[predict] Wrote {args.out} ({len(sub)} rows) in {time.perf_counter()-t0:.1f}s | counts={sub['label'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
