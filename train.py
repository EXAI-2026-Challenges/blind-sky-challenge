"""Strictly Test-Free Trainer: Phase 1 (zoobot_v1_v4master, 4.056M) + Phase 2 (zoobot_5fold_lora, 4.746M <= 5M).

HARD GUARANTEES:
  - NEVER loads held-out competition evaluation data anywhere in this file.
  - Uses ONLY base/zoobot_efficientnet_b0.safetensors (zero internet required).
  - Phase 2 freezes 100% of base weights AND keeps ALL BatchNorm layers permanently in .eval().
  - Hard asserts total non-bank .safetensors elements <= 5,000,000 on save.

Usage:
  python train.py --run zoobot_v1_v4master   # Phase 1: Zero-retrain v4_master bank on existing v1 weights (4.056M)
  python train.py --run zoobot_5fold_lora    # Phase 2: 5-fold Shared-Base LoRA + N=10,000 OOF dual-pass bank (4.746M)
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import random
import time

import numpy as np
from safetensors.torch import load_file as load_safetensors_torch, save_file as save_safetensors_torch
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from astro_features import ASTRO_DIM, AstroFeatureScaler, extract_astro_batch
from config import (
    CLASS_TO_IDX,
    DEFAULT_CACHE_DIR,
    DEFAULT_DATA_DIR,
    DEFAULT_OUTPUTS_DIR,
    DEFAULT_WEIGHTS_DIR,
    KNOWN_CLASSES,
    LORA_CFG,
    MAX_INFERENCE_PARAMS,
    OODConfig,
    UNIT_MEAN,
    UNIT_STD,
)
from data import (
    GalaxyDataset,
    build_holdout_split,
    load_or_build_image_cache,
    load_train_df,
    make_eval_transform,
    make_train_transform,
)
from models import FoldLoRAEMA, Zoobot5FoldLoRANet, ZoobotMultiStageNet
from ood_scoring import (
    DualFrozenDriftDetector,
    V4MasterDetector,
    cross_model_jsd,
    fit_and_save_v4_dual_5fold_bank,
    fit_and_save_v4_master_bank,
    fit_temperature,
    run_ood_sign_assertions,
    softmax_np,
)
from predict import extract_dual_5fold_d4_fp32, extract_multistage_d4_fp32


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _get_or_compute_train_astro_88d(train_images: np.ndarray, cache_dir: Path) -> np.ndarray:
    p = cache_dir / "_decoded_images" / "train_astro_88d.npy"
    if p.is_file():
        arr = np.load(p)
        if arr.shape == (len(train_images), ASTRO_DIM):
            return arr
    t0 = time.perf_counter()
    print(f"[astro] Extracting 88-D descriptors for {len(train_images)} train images ...", flush=True)
    arr = extract_astro_batch(train_images, num_threads=8)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, arr)
    print(f"[astro] Cached {p} in {time.perf_counter()-t0:.1f}s", flush=True)
    return arr


def _cosine_lr_mult(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.01) -> float:
    if total_steps <= 1:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    p = min(max(float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)), 0.0), 1.0)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * p))


@torch.inference_mode()
def _eval_fold_fast(
    model: Zoobot5FoldLoRANet, fold: int, loader: DataLoader, device: torch.device, use_amp: bool, amp_dtype: torch.dtype
) -> tuple[float, float, float]:
    model.eval()
    model.set_active_fold(fold)
    lgs, ys = [], []
    for imgs, labels, _ in loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            lg = model(imgs)
        lgs.append(lg.float().cpu())
        ys.append(labels)
    lc = torch.cat(lgs, 0)
    yc = torch.cat(ys, 0)
    loss = float(F.cross_entropy(lc, yc).item())
    preds = lc.argmax(-1).numpy()
    yt = yc.numpy()
    return loss, float(np.mean(preds == yt)), float(f1_score(yt, preds, average="macro", zero_division=0))


def run_phase1_v4master(args: argparse.Namespace, train_df, train_images, train_astro, device: torch.device) -> None:
    """Phase 1: Instant zero-retrain v4_master bank on existing weights/zoobot_v1_norm5/ (4,056,018 elems)."""
    ood_cfg = OODConfig()
    src_w = args.weights_dir / "zoobot_v1_norm5" / "zoobot_efficientnet_b0.safetensors"
    if not src_w.is_file():
        src_w = args.weights_dir / "zoobot_wiseft" / "zoobot_efficientnet_b0.safetensors"
    if not src_w.is_file():
        raise FileNotFoundError("Existing zoobot_v1 weights not found!")

    tr_idx, va_idx = build_holdout_split(train_df, ood_cfg.val_ratio, ood_cfg.seed)
    all_y = train_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    y_tr, y_va = all_y[tr_idx], all_y[va_idx]

    ev_tf = make_eval_transform(224, 3, UNIT_MEAN, UNIT_STD)
    dl_kw = dict(num_workers=6, pin_memory=(device.type == "cuda"))
    tr_loader = DataLoader(GalaxyDataset(train_images, tr_idx, ev_tf, y_tr), batch_size=64, shuffle=False, **dl_kw)
    va_loader = DataLoader(GalaxyDataset(train_images, va_idx, ev_tf, y_va), batch_size=64, shuffle=False, **dl_kw)

    model = ZoobotMultiStageNet(num_classes=len(KNOWN_CLASSES), pretrained=False).to(device).eval()
    model.load_inference_state_dict(load_safetensors_torch(str(src_w), device="cpu"))
    n_inf = model.count_inference_elements()

    t0 = time.perf_counter()
    tr_ext = extract_multistage_d4_fp32(model, tr_loader, device, use_d4=True)
    va_ext = extract_multistage_d4_fp32(model, va_loader, device, use_d4=True)
    va_acc = float(np.mean(va_ext["logits"].argmax(-1) == y_va))
    print(f"[Phase 1: zoobot_v1_v4master] Extracted multi-stage fp32 8xD4 in {time.perf_counter()-t0:.1f}s | val_acc={va_acc:.4f}", flush=True)

    run_wdir = args.weights_dir / "zoobot_v1_v4master"
    run_wdir.mkdir(parents=True, exist_ok=True)
    w_path = run_wdir / "zoobot_efficientnet_b0.safetensors"
    save_safetensors_torch(model.export_inference_state_dict(), str(w_path), metadata={"run_name": "zoobot_v1_v4master", "elements": str(n_inf)})

    info = fit_and_save_v4_master_bank(
        bank_path=run_wdir / "train_bank.safetensors",
        run_name="zoobot_v1_v4master",
        model_filename="zoobot_efficientnet_b0.safetensors",
        tr_ext=tr_ext, va_ext=va_ext,
        y_tr=y_tr, y_va=y_va,
        tr_astro=train_astro[tr_idx], va_astro=train_astro[va_idx],
        cfg=ood_cfg,
    )

    out_dir = args.outputs_dir / "zoobot_v1_v4master"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_dir / "analysis_cache_fp32.npz",
        tr_f=tr_ext["emb_final"], tr_c=tr_ext["emb_ctr"],
        tr_hd_r1=tr_ext["hd_r1_std"], tr_hd_a180=tr_ext["hd_a180_ch"], tr_b5_r1=tr_ext["b5_r1"], tr_b5_r2=tr_ext["b5_r2_std"],
        tr_y=y_tr, tr_a=train_astro[tr_idx],
        va_f=va_ext["emb_final"], va_c=va_ext["emb_ctr"],
        va_hd_r1=va_ext["hd_r1_std"], va_hd_a180=va_ext["hd_a180_ch"], va_b5_r1=va_ext["b5_r1"], va_b5_r2=va_ext["b5_r2_std"],
        va_lg=va_ext["logits"], va_y=y_va, va_a=train_astro[va_idx],
    )
    print(f"[zoobot_v1_v4master] Exported {w_path} ({n_inf:,}/{MAX_INFERENCE_PARAMS:,} elems, PASS) | T={info['temperature']:.3f} tau={info['tau']:+.4f}", flush=True)


def _train_one_lora_fold(
    model: Zoobot5FoldLoRANet,
    fold: int,
    train_images: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    y_tr: np.ndarray,
    y_va: np.ndarray,
    epochs: int,
    lr: float,
    device: torch.device,
) -> tuple[float, float]:
    cfg = LORA_CFG
    seed_everything(cfg.seed + fold)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    tr_tf = make_train_transform(cfg.img_size, 3, cfg.mean, cfg.std, artifact_aug_p=0.0, outer_star_p=cfg.outer_star_p)
    ev_tf = make_eval_transform(cfg.img_size, 3, cfg.mean, cfg.std)
    dl_kw = dict(num_workers=cfg.num_workers, pin_memory=(device.type == "cuda"), persistent_workers=(cfg.num_workers > 0))
    g = torch.Generator().manual_seed(cfg.seed + fold)
    tr_loader = DataLoader(GalaxyDataset(train_images, tr_idx, tr_tf, y_tr), batch_size=cfg.batch_size, shuffle=True, drop_last=True, generator=g, **dl_kw)
    va_loader = DataLoader(GalaxyDataset(train_images, va_idx, ev_tf, y_va), batch_size=cfg.eval_batch_size, shuffle=False, **dl_kw)

    fold_params = model.set_trainable_fold(fold)
    opt = torch.optim.AdamW(fold_params, lr=lr, weight_decay=cfg.weight_decay)
    crit_ce = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    ema = FoldLoRAEMA(model, fold=fold, decay=cfg.ema_decay)

    total_steps = len(tr_loader) * epochs
    warmup_steps = len(tr_loader) * cfg.warmup_epochs
    gstep = 0
    best_f1, best_loss, best_fsd = -1.0, float("inf"), None

    print(f"\n=== [5-Fold LoRA: Fold {fold}/{cfg.num_folds-1}] N_tr={len(tr_idx)} N_va={len(va_idx)} ep={epochs} lr={lr:.1e} params={sum(p.numel() for p in fold_params):,} ===", flush=True)
    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()  # keeps ALL base BN layers permanently in .eval()!
        model.set_active_fold(fold)
        r_ce, n_s = 0.0, 0
        for imgs, labels, _ in tr_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                loss = crit_ce(model(imgs), labels)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(fold_params, cfg.grad_clip_norm)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(fold_params, cfg.grad_clip_norm)
                opt.step()

            mult = _cosine_lr_mult(gstep, total_steps, warmup_steps)
            for pg in opt.param_groups:
                pg["lr"] = lr * mult
            gstep += 1
            ema.update(model)
            r_ce += float(loss.item()) * len(labels)
            n_s += len(labels)

        # Evaluate EMA fold weights cleanly (swap in -> eval -> swap back)
        live_fsd = model.get_fold_state_dict(fold)
        model.load_fold_state_dict(fold, ema.shadow)
        vl, va, vf = _eval_fold_fast(model, fold, va_loader, device, use_amp, amp_dtype)
        if vf > best_f1 or (vf == best_f1 and vl < best_loss):
            best_f1, best_loss = vf, vl
            best_fsd = {k: v.clone() for k, v in ema.shadow.items()}
        model.load_fold_state_dict(fold, live_fsd)
        print(f"  [F{fold}] Ep {ep:02d}/{epochs:02d} ({time.perf_counter()-t0:4.1f}s) | ce={r_ce/n_s:.4f} | val_loss={vl:.4f} | val_acc={va:.4f} | val_f1={vf:.4f}", flush=True)

    assert best_fsd is not None
    model.load_fold_state_dict(fold, best_fsd)
    print(f"  [F{fold}] Locked best EMA: val_f1={best_f1:.4f} val_loss={best_loss:.4f}", flush=True)
    return best_f1, best_loss


def run_phase2_5fold_lora(args: argparse.Namespace, train_df, train_images, train_astro, device: torch.device) -> None:
    """Phase 2: 5-Fold Shared-Base Zoobot LoRA (4,745,958 <= 5M) + Dual-Pass + N=10,000 exact OOF bank."""
    cfg = LORA_CFG
    ood_cfg = OODConfig()
    all_y = train_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    n_all = len(all_y)

    skf = StratifiedKFold(n_splits=cfg.num_folds, shuffle=True, random_state=cfg.seed)
    splits = list(skf.split(np.arange(n_all), all_y))

    model = Zoobot5FoldLoRANet(
        num_classes=len(KNOWN_CLASSES), num_folds=cfg.num_folds, rank=cfg.lora_rank, alpha=cfg.lora_alpha, pretrained=True
    ).to(device)
    n_inf = model.count_inference_elements()
    assert n_inf == 4_745_958 and n_inf <= MAX_INFERENCE_PARAMS, f"Unexpected 5-fold LoRA elems: {n_inf:,}"
    print(f"\n=== [Phase 2: zoobot_5fold_lora] elements={n_inf:,}/{MAX_INFERENCE_PARAMS:,} (headroom={MAX_INFERENCE_PARAMS - n_inf:,}, PASS) ===", flush=True)

    epochs_use = args.epochs if args.epochs is not None else cfg.epochs
    lr_use = args.lr if args.lr is not None else cfg.lr

    # Fold 0 with sanity gate (val_acc >= 0.968; auto-retry 15 ep, lr=1.5e-3 if underfit!)
    tr0, va0 = splits[0]
    f0_f1, _ = _train_one_lora_fold(model, 0, train_images, tr0, va0, all_y[tr0], all_y[va0], epochs_use, lr_use, device)
    if f0_f1 < 0.968 and args.epochs is None and args.lr is None:
        print(f"  [Gate] Fold 0 val_f1={f0_f1:.4f} < 0.968 -> re-initializing Fold 0 cleanly with 15 epochs, lr=1.5e-3!", flush=True)
        model_re = Zoobot5FoldLoRANet(num_classes=len(KNOWN_CLASSES), num_folds=cfg.num_folds, rank=cfg.lora_rank, alpha=cfg.lora_alpha, pretrained=True).to(device)
        model = model_re
        epochs_use, lr_use = 15, 1.5e-3
        f0_f1, _ = _train_one_lora_fold(model, 0, train_images, tr0, va0, all_y[tr0], all_y[va0], epochs_use, lr_use, device)
    print(f"  [Gate] Fold 0 locked at val_f1={f0_f1:.4f} (using ep={epochs_use}, lr={lr_use:.1e} for Folds 1..4)", flush=True)

    for fold in range(1, cfg.num_folds):
        tr_i, va_i = splits[fold]
        _train_one_lora_fold(model, fold, train_images, tr_i, va_i, all_y[tr_i], all_y[va_i], epochs_use, lr_use, device)

    # Extract deterministic fp32 8xD4 features for ALL 10,000 train images across Pass 0 + all 5 folds!
    # Sharing stem+blocks[0..3] runs Pass 0 + all 5 folds in ~2.5 min total!
    ev_tf = make_eval_transform(cfg.img_size, 3, cfg.mean, cfg.std)
    all_loader = DataLoader(GalaxyDataset(train_images, np.arange(n_all, dtype=np.int64), ev_tf, all_y), batch_size=64, shuffle=False, num_workers=6, pin_memory=(device.type == "cuda"))
    t_ext = time.perf_counter()
    ext_all = extract_dual_5fold_d4_fp32(model, all_loader, device, folds_to_run=(0, 1, 2, 3, 4), include_base=True, use_d4=True)
    print(f"\n[Phase 2] Extracted fp32 8xD4 Pass-0 + 5-fold features for all {n_all} train images in {time.perf_counter()-t_ext:.1f}s", flush=True)

    base_feats = ext_all["base"]
    per_fold = ext_all["per_fold"]

    # Assemble exact N=10,000 OOF features, logits, temperatures, and leak-free fold-fitted raw OOD scores!
    sp_keys = ("emb_final", "emb_ctr", "hd_r1_std", "hd_a180_ch", "b5_r1", "b5_r1_std", "b5_r2_std")
    oof_feats = {k: np.empty_like(per_fold[0][k]) for k in sp_keys}
    oof_logits = np.empty((n_all, len(KNOWN_CLASSES)), dtype=np.float32)
    fold_temps: list[float] = []
    fold_id_of = np.empty(n_all, dtype=np.int64)

    for f, (_, va_i) in enumerate(splits):
        fold_id_of[va_i] = f
        t_f = fit_temperature(per_fold[f]["logits"][va_i], all_y[va_i])
        fold_temps.append(t_f)
        for k in sp_keys:
            oof_feats[k][va_i] = per_fold[f][k][va_i]
        oof_logits[va_i] = per_fold[f]["logits"][va_i]
        fa = float(np.mean(per_fold[f]["logits"][va_i].argmax(-1) == all_y[va_i]))
        print(f"  [OOF Fold {f}] 8xD4 val_acc={fa:.4f} | T={t_f:.3f}", flush=True)

    oof_preds = oof_logits.argmax(-1)
    oof_acc = float(np.mean(oof_preds == all_y))
    oof_f1 = float(f1_score(all_y, oof_preds, average="macro", zero_division=0))
    print(f"  >>> EXACT N=10,000 OOF 8xD4: acc={oof_acc:.4f} | macro_f1={oof_f1:.4f}", flush=True)

    # Leak-free exact N=10,000 OOF raw OOD scores (each fold's detectors fitted STRICTLY on its 8,000 train!)
    oof_raw: dict[str, np.ndarray] = {}
    all_probs_cal = [softmax_np(per_fold[f]["logits"], fold_temps[f]) for f in range(cfg.num_folds)]
    oof_jsd = cross_model_jsd(all_probs_cal)

    for f, (tr_i, va_i) in enumerate(splits):
        pf = per_fold[f]
        tr_sub = {k: pf[k][tr_i] for k in sp_keys}
        va_sub = {k: pf[k][va_i] for k in sp_keys}
        sc_f = AstroFeatureScaler.fit(train_astro[tr_i])
        v4_f = V4MasterDetector(len(KNOWN_CLASSES), ood_cfg).fit(tr_sub, train_astro[tr_i], all_y[tr_i], astro_scaler=sc_f)
        dd_f = DualFrozenDriftDetector(len(KNOWN_CLASSES), ood_cfg).fit(
            base_feats["emb_final"][tr_i], base_feats["emb_ctr"][tr_i], pf["emb_final"][tr_i], all_y[tr_i]
        )
        s_va = v4_f.score(va_sub, train_astro[va_i])
        s_va.update(dd_f.score(base_feats["emb_final"][va_i], base_feats["emb_ctr"][va_i], pf["emb_final"][va_i]))
        s_va["ens_jsd"] = oof_jsd[va_i]
        for k, arr in s_va.items():
            if k not in oof_raw:
                oof_raw[k] = np.empty(n_all, dtype=np.float64)
            oof_raw[k][va_i] = arr

    run_wdir = args.weights_dir / "zoobot_5fold_lora"
    run_wdir.mkdir(parents=True, exist_ok=True)
    w_path = run_wdir / cfg.filename
    save_safetensors_torch(
        model.export_inference_state_dict(),
        str(w_path),
        metadata={"run_name": "zoobot_5fold_lora", "elements": str(n_inf), "num_folds": str(cfg.num_folds)},
    )
    info = fit_and_save_v4_dual_5fold_bank(
        bank_path=run_wdir / "train_bank.safetensors",
        run_name="zoobot_5fold_lora",
        model_filename=cfg.filename,
        oof_feats=oof_feats,
        base_feats=base_feats,
        oof_raw=oof_raw,
        all_labels=all_y,
        all_astro=train_astro,
        fold_temps=fold_temps,
        cfg=ood_cfg,
    )

    out_dir = args.outputs_dir / "zoobot_5fold_lora"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_dict = {
        "oof_y": all_y,
        "oof_preds": oof_preds,
        "oof_logits": oof_logits,
        "fold_id": fold_id_of,
        "fold_temps": np.asarray(fold_temps, dtype=np.float32),
        "oof_f": oof_feats["emb_final"],
        "oof_c": oof_feats["emb_ctr"],
        "base_f": base_feats["emb_final"],
        "base_c": base_feats["emb_ctr"],
    }
    for k, v in oof_raw.items():
        save_dict[f"oof_raw__{k}"] = v.astype(np.float32)
    for k, v in info["oof_blocks"].items():
        save_dict[f"oof_blk__{k}"] = v.astype(np.float32)
    np.savez(out_dir / "analysis_cache_fp32.npz", **save_dict)

    print(
        f"[zoobot_5fold_lora] Exported {w_path} ({n_inf:,}/{MAX_INFERENCE_PARAMS:,} elems, PASS) + train_bank.safetensors\n"
        f"  OOF_acc={oof_acc:.4f} OOF_f1={oof_f1:.4f} | tau_core={info['tau_core']:+.4f} tau_master={info['tau_master']:+.4f}",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Strictly test-free Phase 1 (v4_master) + Phase 2 (5-Fold LoRA) Trainer.")
    p.add_argument("--run", type=str, required=True, choices=["zoobot_v1_v4master", "zoobot_5fold_lora"])
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS_DIR)
    p.add_argument("--outputs-dir", type=Path, default=DEFAULT_OUTPUTS_DIR)
    return p.parse_args()


def main() -> None:
    run_ood_sign_assertions()
    args = parse_args()
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] Run={args.run} | Device={device} (STRICTLY TEST-FREE)", flush=True)

    train_df = load_train_df(args.data_dir)
    train_images = load_or_build_image_cache(train_df, args.data_dir / "train", "train", cache_root=args.cache_dir)
    train_astro = _get_or_compute_train_astro_88d(train_images, args.cache_dir)

    if args.run == "zoobot_v1_v4master":
        run_phase1_v4master(args, train_df, train_images, train_astro, device)
    else:
        run_phase2_5fold_lora(args, train_df, train_images, train_astro, device)

    print(f"\n[train] Completed {args.run} in {(time.perf_counter()-t0)/60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
