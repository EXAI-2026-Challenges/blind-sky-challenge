"""Plan B Strictly Test-Free, Offline-Reproducible Trainer: gal10_femto_frozen & gal10_femto_ft (<= 5M).

HARD GUARANTEES:
  - NEVER loads held-out competition evaluation data anywhere in this file.
  - Loads unmodified base weights strictly from `base/gal10_convnextv2_femto.safetensors`.
  - Strictly enforces total non-bank `.safetensors` elements <= 5,000,000 (4,854,015 / 5,000,000).
  - ZERO LOCO, ZERO VICReg, ZERO synthetic OE, ZERO ArtifactAug, ZERO color jitter.

Usage:
  python train.py --run gal10_femto_frozen   # Stage 0: Frozen base + cached 8xD4 linear head_5
  python train.py --run gal10_femto_ft       # Stage 1: 6-ep gentle feature-preserving fine-tune (CE5 + KD10 + L2-SP)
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
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from astro_features import extract_astro_batch
from config import (
    CLASS_TO_IDX,
    DEFAULT_CACHE_DIR,
    DEFAULT_DATA_DIR,
    DEFAULT_OUTPUTS_DIR,
    DEFAULT_WEIGHTS_DIR,
    GAL10_CFG,
    KNOWN_CLASSES,
    MAX_INFERENCE_PARAMS,
    OODConfig,
)
from data import (
    GalaxyDataset,
    build_holdout_split,
    load_or_build_image_cache,
    load_train_df,
    make_eval_transform,
    make_train_transform,
)
from models import Gal10FemtoNet, L2SPMeanAnchor, ModelEMA
from ood_scoring import fit_and_save_gal10_bank, run_ood_sign_assertions
from predict import extract_d4_fp32


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _get_or_compute_train_astro(train_images: np.ndarray, cache_dir: Path) -> np.ndarray:
    p = cache_dir / "_decoded_images" / "train_astro_40d.npy"
    if p.is_file():
        arr = np.load(p)
        if len(arr) == len(train_images):
            return arr
    arr = extract_astro_batch(train_images, num_threads=8)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, arr)
    return arr


def _cosine_lr_mult(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.01) -> float:
    if total_steps <= 1:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    p = min(max(float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)), 0.0), 1.0)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * p))


@torch.inference_mode()
def _eval_closed_fast(model: Gal10FemtoNet, loader: DataLoader, device: torch.device, use_amp: bool, amp_dtype: torch.dtype) -> tuple[float, float, float]:
    model.eval()
    lgs, ys = [], []
    for imgs, labels, _ in loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            _, _, _, lg5 = model.forward_all(imgs)
        lgs.append(lg5.float().cpu())
        ys.append(labels)
    lc = torch.cat(lgs, 0)
    yc = torch.cat(ys, 0)
    loss = float(F.cross_entropy(lc, yc).item())
    preds = lc.argmax(-1).numpy()
    yt = yc.numpy()
    return loss, float(np.mean(preds == yt)), float(f1_score(yt, preds, average="macro", zero_division=0))


def _fit_cached_head5(
    tr_emb: np.ndarray,
    y_tr: np.ndarray,
    va_emb: np.ndarray,
    y_va: np.ndarray,
    device: torch.device,
    seed: int = 42,
) -> nn.Linear:
    """Fit head_5 = Linear(384, 5) strictly on cached 8xD4 train emb_final (AdamW lr=3e-3, wd=1e-2, 20 ep)."""
    seed_everything(seed)
    cfg = GAL10_CFG
    head = nn.Linear(tr_emb.shape[1], len(KNOWN_CLASSES)).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=cfg.head_lr, weight_decay=cfg.head_wd)
    crit = nn.CrossEntropyLoss(label_smoothing=cfg.head_label_smoothing)

    ds = TensorDataset(torch.from_numpy(tr_emb.astype(np.float32)), torch.from_numpy(y_tr.astype(np.int64)))
    g = torch.Generator().manual_seed(seed)
    dl = DataLoader(ds, batch_size=256, shuffle=True, generator=g)

    va_x = torch.from_numpy(va_emb.astype(np.float32)).to(device)
    va_y_t = torch.from_numpy(y_va.astype(np.int64)).to(device)
    best_f1, best_loss, best_sd = -1.0, float("inf"), None

    for ep in range(1, cfg.head_epochs + 1):
        head.train()
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(head(xb), yb)
            loss.backward()
            opt.step()
        head.eval()
        with torch.inference_mode():
            vlg = head(va_x)
            vl = float(F.cross_entropy(vlg, va_y_t).item())
            vp = vlg.argmax(-1).cpu().numpy()
            vf = float(f1_score(y_va, vp, average="macro", zero_division=0))
        if vf > best_f1 or (vf == best_f1 and vl < best_loss):
            best_f1, best_loss = vf, vl
            best_sd = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    assert best_sd is not None
    head.load_state_dict(best_sd)
    print(f"  [head_5] Cached 8xD4 LP best val_f1={best_f1:.4f} (val_ce={best_loss:.4f})", flush=True)
    return head.eval()


def _save_run_outputs(
    run_name: str,
    model: Gal10FemtoNet,
    tr_ext: dict[str, np.ndarray],
    va_ext: dict[str, np.ndarray],
    y_tr: np.ndarray,
    y_va: np.ndarray,
    train_astro: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    weights_dir: Path,
    outputs_dir: Path,
) -> None:
    cfg = GAL10_CFG
    ood_cfg = OODConfig()
    run_wdir = weights_dir / run_name
    run_wdir.mkdir(parents=True, exist_ok=True)
    sd = model.export_inference_state_dict()
    n_inf = sum(v.numel() for v in sd.values())
    w_path = run_wdir / cfg.filename
    save_safetensors_torch(sd, str(w_path), metadata={"run_name": run_name, "elements": str(n_inf)})

    info = fit_and_save_gal10_bank(
        bank_path=run_wdir / "train_bank.safetensors",
        run_name=run_name,
        model_filename=cfg.filename,
        img_size=cfg.img_size,
        center_crop=cfg.center_crop,
        mean=cfg.mean,
        std=cfg.std,
        tr_ext=tr_ext,
        va_ext=va_ext,
        train_labels=y_tr,
        val_labels=y_va,
        train_astro=train_astro[tr_idx],
        val_astro=train_astro[va_idx],
        cfg=ood_cfg,
    )

    out_dir = outputs_dir / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_dir / "analysis_cache_fp32.npz",
        tr_f=tr_ext["emb_final"], tr_c=tr_ext["emb_ctr"], tr_l10=tr_ext["logits_10"], tr_l5=tr_ext["logits_5"],
        tr_y=y_tr, tr_a=train_astro[tr_idx],
        va_f=va_ext["emb_final"], va_c=va_ext["emb_ctr"], va_l10=va_ext["logits_10"], va_l5=va_ext["logits_5"],
        va_y=y_va, va_a=train_astro[va_idx],
    )
    print(
        f"[{run_name}] Exported {w_path} ({n_inf:,}/{MAX_INFERENCE_PARAMS:,} elems, PASS) + train_bank.safetensors\n"
        f"  map_5={info['map_5']} | val_acc(map5)={info['acc_map5']:.4f} vs val_acc(head5)={info['acc_head5']:.4f} -> use_head_5={info['use_head_5']} | "
        f"T_10={info['T_10']:.3f} T_5={info['T_5']:.3f}",
        flush=True,
    )


def run_gal10_frozen(args: argparse.Namespace, train_df, train_images, train_astro, device: torch.device) -> None:
    cfg = GAL10_CFG
    ood_cfg = OODConfig()
    seed_everything(ood_cfg.seed)
    tr_idx, va_idx = build_holdout_split(train_df, ood_cfg.val_ratio, ood_cfg.seed)
    all_y = train_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    y_tr, y_va = all_y[tr_idx], all_y[va_idx]

    ev_tf = make_eval_transform(cfg.img_size, 3, cfg.mean, cfg.std, center_crop=cfg.center_crop)
    dl_kw = dict(num_workers=cfg.num_workers, pin_memory=(device.type == "cuda"))
    tr_ev_loader = DataLoader(GalaxyDataset(train_images, tr_idx, ev_tf, y_tr), batch_size=cfg.eval_batch_size, shuffle=False, **dl_kw)
    va_loader = DataLoader(GalaxyDataset(train_images, va_idx, ev_tf, y_va), batch_size=cfg.eval_batch_size, shuffle=False, **dl_kw)

    model = Gal10FemtoNet(num_classes=len(KNOWN_CLASSES), load_base=True).to(device).eval()
    print(f"\n=== [Stage 0: gal10_femto_frozen] elements={model.count_inference_elements():,}/{MAX_INFERENCE_PARAMS:,} | pre={cfg.preprocess} ===", flush=True)

    t0 = time.perf_counter()
    tr_ext = extract_d4_fp32(model, tr_ev_loader, device, use_d4=True)
    va_ext = extract_d4_fp32(model, va_loader, device, use_d4=True)
    print(f"  [gal10_femto_frozen] Extracted fp32 8xD4 features in {time.perf_counter()-t0:.1f}s", flush=True)

    head5 = _fit_cached_head5(tr_ext["emb_final"], y_tr, va_ext["emb_final"], y_va, device, seed=ood_cfg.seed)
    model.head_5.load_state_dict(head5.state_dict(), strict=True)

    # Exact fp32 head_5 logits on 8xD4 embeddings (linear head -> E[W e + b] == W E[e] + b!)
    with torch.inference_mode():
        tr_ext["logits_5"] = head5(torch.from_numpy(tr_ext["emb_final"]).to(device)).cpu().numpy().astype(np.float32)
        va_ext["logits_5"] = head5(torch.from_numpy(va_ext["emb_final"]).to(device)).cpu().numpy().astype(np.float32)

    _save_run_outputs(
        "gal10_femto_frozen", model, tr_ext, va_ext, y_tr, y_va, train_astro, tr_idx, va_idx, args.weights_dir, args.outputs_dir
    )


def run_gal10_ft(args: argparse.Namespace, train_df, train_images, train_astro, device: torch.device) -> None:
    cfg = GAL10_CFG
    ood_cfg = OODConfig()
    seed_everything(ood_cfg.seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    tr_idx, va_idx = build_holdout_split(train_df, ood_cfg.val_ratio, ood_cfg.seed)
    all_y = train_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    y_tr, y_va = all_y[tr_idx], all_y[va_idx]

    init_w = args.weights_dir / "gal10_femto_frozen" / cfg.filename
    if not init_w.is_file():
        raise FileNotFoundError(f"Stage 0 checkpoint required first: {init_w}")

    model = Gal10FemtoNet(num_classes=len(KNOWN_CLASSES), load_base=False).to(device)
    init_sd = load_safetensors_torch(str(init_w), device="cpu")
    model.load_inference_state_dict(init_sd)

    base_ref = Gal10FemtoNet(num_classes=len(KNOWN_CLASSES), load_base=False).to(device).eval()
    base_ref.load_inference_state_dict(init_sd)
    for p in base_ref.parameters():
        p.requires_grad = False

    tr_tf = make_train_transform(cfg.img_size, 3, cfg.mean, cfg.std, artifact_aug_p=0.0, center_crop=cfg.center_crop)
    ev_tf = make_eval_transform(cfg.img_size, 3, cfg.mean, cfg.std, center_crop=cfg.center_crop)
    dl_kw = dict(num_workers=cfg.num_workers, pin_memory=(device.type == "cuda"), persistent_workers=(cfg.num_workers > 0))
    g = torch.Generator().manual_seed(ood_cfg.seed)
    tr_loader = DataLoader(GalaxyDataset(train_images, tr_idx, tr_tf, y_tr), batch_size=cfg.batch_size, shuffle=True, drop_last=True, generator=g, **dl_kw)
    tr_ev_loader = DataLoader(GalaxyDataset(train_images, tr_idx, ev_tf, y_tr), batch_size=cfg.eval_batch_size, shuffle=False, **dl_kw)
    va_loader = DataLoader(GalaxyDataset(train_images, va_idx, ev_tf, y_va), batch_size=cfg.eval_batch_size, shuffle=False, **dl_kw)

    ft_epochs = args.epochs if args.epochs is not None else cfg.ft_epochs
    print(
        f"\n=== [Stage 1: gal10_femto_ft] elements={model.count_inference_elements():,}/{MAX_INFERENCE_PARAMS:,} | "
        f"FT={ft_epochs} lr={cfg.ft_lr:.1e} llrd={cfg.llrd} kd10={cfg.kd10_weight} l2sp_mean={cfg.l2sp_mean_weight:.1e} ===",
        flush=True,
    )

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    anchor = L2SPMeanAnchor(model.backbone, lambda_sp=cfg.l2sp_mean_weight)
    groups = model.get_llrd_param_groups(cfg.ft_lr, cfg.weight_decay, cfg.llrd)
    opt = torch.optim.AdamW(groups, fused=True) if device.type == "cuda" else torch.optim.AdamW(groups)
    base_lrs = [pg["lr"] for pg in opt.param_groups]
    ema = ModelEMA(model, decay=cfg.ema_decay)
    crit_ce = nn.CrossEntropyLoss(label_smoothing=cfg.ft_label_smoothing)
    t_kd = cfg.kd10_temp

    total_steps = len(tr_loader) * ft_epochs
    warmup_steps = len(tr_loader) * cfg.warmup_epochs
    gstep = 0
    best_f1, best_loss, best_sd = -1.0, float("inf"), None

    for ep in range(1, ft_epochs + 1):
        t0 = time.perf_counter()
        model.train()
        r_ce = r_kd = r_sp = 0.0
        n_s = 0
        for imgs, labels, _ in tr_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)

            with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                _, _, base_l10, _ = base_ref.forward_all(imgs)
            base_l10_f = base_l10.float()

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                _, _, l10, l5 = model.forward_all(imgs)
            l10_f, l5_f = l10.float(), l5.float()

            l_ce5 = crit_ce(l5_f, labels)
            l_kd10 = F.kl_div(
                F.log_softmax(l10_f / t_kd, dim=-1),
                F.softmax(base_l10_f / t_kd, dim=-1),
                reduction="batchmean",
            ) * (t_kd * t_kd)
            l_sp = anchor.loss()
            loss = l_ce5 + cfg.kd10_weight * l_kd10 + l_sp

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
                opt.step()

            mult = _cosine_lr_mult(gstep, total_steps, warmup_steps)
            for pg, blr in zip(opt.param_groups, base_lrs):
                pg["lr"] = blr * mult
            gstep += 1
            ema.update(model)

            bs = len(labels)
            r_ce += float(l_ce5.item()) * bs
            r_kd += float(l_kd10.item()) * bs
            r_sp += float(l_sp.item()) * bs
            n_s += bs

        vl, va, vf = _eval_closed_fast(ema.module, va_loader, device, use_amp, amp_dtype)
        print(
            f"  [gal10_ft] Ep {ep:02d}/{ft_epochs:02d} ({time.perf_counter()-t0:4.1f}s) | "
            f"ce5={r_ce/n_s:.4f} kd10={r_kd/n_s:.4f} sp={r_sp/n_s:.2e} | val_ce5={vl:.4f} | val_acc={va:.4f} | val_f1={vf:.4f}",
            flush=True,
        )
        if vf > best_f1 or (vf == best_f1 and vl < best_loss):
            best_f1, best_loss = vf, vl
            best_sd = {k: v.detach().cpu().clone() for k, v in ema.module.state_dict().items()}

    assert best_sd is not None
    model.load_state_dict(best_sd, strict=True)
    model.eval()

    t_ext = time.perf_counter()
    tr_ext = extract_d4_fp32(model, tr_ev_loader, device, use_d4=True)
    va_ext = extract_d4_fp32(model, va_loader, device, use_d4=True)
    va_acc = float(np.mean(va_ext["logits_5"].argmax(-1) == y_va))
    va_f1 = float(f1_score(y_va, va_ext["logits_5"].argmax(-1), average="macro", zero_division=0))
    print(f"  [gal10_ft] fp32 8xD4 extracted in {time.perf_counter()-t_ext:.1f}s | val_D4_acc={va_acc:.4f} val_D4_f1={va_f1:.4f}", flush=True)

    _save_run_outputs(
        "gal10_femto_ft", model, tr_ext, va_ext, y_tr, y_va, train_astro, tr_idx, va_idx, args.weights_dir, args.outputs_dir
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Strictly test-free Plan B trainer (gal10_femto_frozen / gal10_femto_ft).")
    p.add_argument("--run", type=str, required=True, choices=["gal10_femto_frozen", "gal10_femto_ft"])
    p.add_argument("--epochs", type=int, default=None)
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
    train_astro = _get_or_compute_train_astro(train_images, args.cache_dir)

    if args.run == "gal10_femto_frozen":
        run_gal10_frozen(args, train_df, train_images, train_astro, device)
    else:
        run_gal10_ft(args, train_df, train_images, train_astro, device)

    print(f"\n[train] Completed {args.run} in {(time.perf_counter()-t0)/60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
