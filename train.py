"""Strictly Test-Free, Offline-Reproducible Trainer: ConvNeXt-Nano Teacher -> <=5M Relational/Embedding KD.

HARD GUARANTEES:
  - NEVER loads held-out competition evaluation data anywhere in this file (100% audit-ready for offline train.sh).
  - Loads unmodified pretrained base weights strictly from `base/`.
  - Teacher weights (>5M) stay strictly in `outputs/teacher/` — NEVER saved in `weights/` and NEVER loaded by `predict.py`.
  - All students saved in `weights/<run>/` strictly assert total non-bank `.safetensors` elements <= 5,000,000.
  - ZERO LOCO, ZERO VICReg, ZERO synthetic OE, ZERO ArtifactAug, ZERO color jitter.

Usage:
  python train.py --run teacher_cnx_nano   # Step 1: 10-ep L2-SP ConvNeXt-Nano teacher (14.96M, outputs/teacher/ ONLY)
  python train.py --run zoobot_e0_l2sp     # Step 2: 12-ep Clean CE + L2-SP control (4,056,018 elems <= 5M)
  python train.py --run zoobot_e0_kd       # Step 3A: 16-ep Relational/Embedding/Logit KD (4,056,018 elems <= 5M)
  python train.py --run femto_kd           # Step 3B: 22-ep Relational/Embedding/Logit KD (4,850,165 elems <= 5M)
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
from torch.utils.data import DataLoader

from astro_features import extract_astro_batch
from config import (
    CLASS_TO_IDX,
    DEFAULT_CACHE_DIR,
    DEFAULT_DATA_DIR,
    DEFAULT_OUTPUTS_DIR,
    DEFAULT_WEIGHTS_DIR,
    FEMTO_KD_CFG,
    KDConfig,
    KNOWN_CLASSES,
    MAX_INFERENCE_PARAMS,
    ModelRunConfig,
    OODConfig,
    TEACHER_CNX_NANO_CFG,
    ZOOBOT_E0_KD_CFG,
    ZOOBOT_E0_L2SP_CFG,
)
from data import (
    DualNormGalaxyDataset,
    GalaxyDataset,
    build_holdout_split,
    load_or_build_image_cache,
    load_train_df,
    make_eval_transform,
    make_train_transform,
)
from models import BaseCompactNet, L2SPAnchor, ModelEMA, build_model
from ood_scoring import fit_and_save_v2_bank, run_ood_sign_assertions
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
    t0 = time.perf_counter()
    print(f"[astro] Extracting 40-D descriptors for {len(train_images)} train images ...", flush=True)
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
def _eval_closed_fast(
    model: BaseCompactNet, loader: DataLoader, device: torch.device, use_amp: bool, amp_dtype: torch.dtype
) -> tuple[float, float, float]:
    model.eval()
    lgs, ys = [], []
    for imgs, labels, _ in loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            _, lg = model.forward_features_and_logits(imgs)
        lgs.append(lg.float().cpu())
        ys.append(labels)
    lc = torch.cat(lgs, 0)
    yc = torch.cat(ys, 0)
    loss = float(F.cross_entropy(lc, yc).item())
    preds = lc.argmax(-1).numpy()
    yt = yc.numpy()
    return loss, float(np.mean(preds == yt)), float(f1_score(yt, preds, average="macro", zero_division=0))


@torch.inference_mode()
def _eval_kd_val_fast(
    student: BaseCompactNet,
    teacher: BaseCompactNet,
    val_loader: DataLoader,
    kd_cfg: KDConfig,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> tuple[float, float, float]:
    """Strict val-only selection metric: macro-F1 (tie-break: val KD+CE loss)."""
    student.eval()
    teacher.eval()
    t_kd = kd_cfg.kd_temp
    lgs, ys = [], []
    loss_sum, n_s = 0.0, 0
    for xt, xs, labels in val_loader:
        xt = xt.to(device, non_blocking=True)
        xs = xs.to(device, non_blocking=True)
        labels_d = labels.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            _, _, zt = teacher.forward_multilayer(xt)
            _, _, zs = student.forward_multilayer(xs)
        zs_f, zt_f = zs.float(), zt.float()
        ce = F.cross_entropy(zs_f, labels_d)
        kd = F.kl_div(F.log_softmax(zs_f / t_kd, dim=-1), F.softmax(zt_f / t_kd, dim=-1), reduction="batchmean") * (t_kd * t_kd)
        loss_sum += float((kd_cfg.w_ce * ce + kd_cfg.w_kd * kd).item()) * len(labels)
        n_s += len(labels)
        lgs.append(zs_f.cpu())
        ys.append(labels)
    lc = torch.cat(lgs, 0)
    yc = torch.cat(ys, 0)
    preds = lc.argmax(-1).numpy()
    yt = yc.numpy()
    return loss_sum / max(1, n_s), float(np.mean(preds == yt)), float(f1_score(yt, preds, average="macro", zero_division=0))


@torch.no_grad()
def _inductive_update_bn(train_loader: DataLoader, model: nn.Module, device: torch.device) -> None:
    """Recalibrate BatchNorm running stats strictly on real ID training images ONLY (no-op for ConvNeXt LayerNorm)."""
    momenta = {}
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.reset_running_stats()
            momenta[module] = module.momentum
    if not momenta:
        return
    was_training = model.training
    model.train()
    for module in momenta:
        module.momentum = None
    for batch in train_loader:
        imgs = batch[0].to(device, non_blocking=True)
        model(imgs)
    for module, m in momenta.items():
        module.momentum = m
    model.train(was_training)


def _train_l2sp_clean(
    cfg: ModelRunConfig,
    train_images: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    y_tr: np.ndarray,
    y_va: np.ndarray,
    device: torch.device,
    seed: int = 42,
    ft_epochs_override: int | None = None,
) -> tuple[BaseCompactNet, dict[str, np.ndarray], dict[str, np.ndarray], int]:
    """Gentle Clean-CE + L2-SP fine-tuning (ZERO OE, ZERO VICReg, ZERO ArtifactAug)."""
    seed_everything(seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    tr_tf = make_train_transform(cfg.img_size, cfg.in_chans, cfg.mean, cfg.std, cfg.asinh_alpha, artifact_aug_p=0.0)
    ev_tf = make_eval_transform(cfg.img_size, cfg.in_chans, cfg.mean, cfg.std, cfg.asinh_alpha)
    dl_kw = dict(num_workers=cfg.num_workers, pin_memory=(device.type == "cuda"), persistent_workers=(cfg.num_workers > 0))
    g = torch.Generator().manual_seed(seed)
    tr_loader = DataLoader(GalaxyDataset(train_images, tr_idx, tr_tf, y_tr), batch_size=cfg.batch_size, shuffle=True, drop_last=True, generator=g, **dl_kw)
    tr_ev_loader = DataLoader(GalaxyDataset(train_images, tr_idx, ev_tf, y_tr), batch_size=cfg.eval_batch_size, shuffle=False, **dl_kw)
    va_loader = DataLoader(GalaxyDataset(train_images, va_idx, ev_tf, y_va), batch_size=cfg.eval_batch_size, shuffle=False, **dl_kw)

    model = build_model(cfg.model_key, num_classes=len(KNOWN_CLASSES), pretrained=True).to(device)
    n_inf = model.count_inference_elements()
    ft_epochs = ft_epochs_override if ft_epochs_override is not None else cfg.ft_epochs
    print(
        f"\n=== [train:{cfg.model_key}] elements={n_inf:,} | {cfg.in_chans}ch@{cfg.img_size} | "
        f"LP={cfg.lp_epochs} FT={ft_epochs} lr={cfg.ft_lr:.1e} llrd={cfg.llrd} l2sp={cfg.l2sp_weight:.1e} ===",
        flush=True,
    )

    crit_ce = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)

    # Stage A: Linear Probe Warmup (keeps pretrained backbone & BN untouched!)
    if cfg.lp_epochs > 0:
        model.freeze_backbone()
        lp_opt = torch.optim.AdamW(model.head.parameters(), lr=cfg.lp_lr, weight_decay=1e-2)
        for ep in range(1, cfg.lp_epochs + 1):
            t0 = time.perf_counter()
            model.train()
            bns_lp = model.set_bn_eval()
            r_ce, n_s = 0.0, 0
            for imgs, labels, _ in tr_loader:
                imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                lp_opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    loss = crit_ce(model(imgs), labels)
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.step(lp_opt)
                    scaler.update()
                else:
                    loss.backward()
                    lp_opt.step()
                r_ce += float(loss.item()) * len(labels)
                n_s += len(labels)
            model.restore_bn_train(bns_lp)
            vl, va, vf = _eval_closed_fast(model, va_loader, device, use_amp, amp_dtype)
            print(f"  [{cfg.model_key}:LP] Ep {ep:02d}/{cfg.lp_epochs:02d} ({time.perf_counter()-t0:4.1f}s) | ce={r_ce/max(1,n_s):.4f} | val_loss={vl:.4f} | val_acc={va:.4f} | val_f1={vf:.4f}", flush=True)

    # Stage B: Gentle LLRD Fine-Tuning + L2-SP anchoring to exact pretrained theta_0
    model.unfreeze_all()
    anchor = L2SPAnchor(model.backbone, lambda_sp=cfg.l2sp_weight)
    groups = model.get_llrd_param_groups(cfg.ft_lr, cfg.weight_decay, cfg.llrd, head_weight_decay=0.05)
    opt = torch.optim.AdamW(groups, fused=True) if device.type == "cuda" else torch.optim.AdamW(groups)
    base_lrs = [pg["lr"] for pg in opt.param_groups]
    ema = ModelEMA(model, decay=cfg.ema_decay)

    total_steps = len(tr_loader) * ft_epochs
    warmup_steps = len(tr_loader) * cfg.warmup_epochs
    gstep = 0
    best_f1, best_loss, best_sd = -1.0, float("inf"), None

    for ep in range(1, ft_epochs + 1):
        t0 = time.perf_counter()
        model.train()
        r_ce = r_sp = 0.0
        n_s = 0

        for imgs, labels, _ in tr_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(imgs)
                ce = crit_ce(logits, labels)
            sp = anchor.loss() if cfg.l2sp_weight > 0.0 else ce.new_zeros(())
            loss = ce + sp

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
            r_ce += float(ce.item()) * bs
            r_sp += float(sp.item()) * bs
            n_s += bs

        vl, va, vf = _eval_closed_fast(ema.module, va_loader, device, use_amp, amp_dtype)
        print(
            f"  [{cfg.model_key}:FT] Ep {ep:02d}/{ft_epochs:02d} ({time.perf_counter()-t0:4.1f}s) | "
            f"ce={r_ce/max(1,n_s):.4f} | l2sp={r_sp/max(1,n_s):.4f} | "
            f"val_loss={vl:.4f} | val_acc={va:.4f} | val_f1={vf:.4f}",
            flush=True,
        )
        if vf > best_f1 or (vf == best_f1 and vl < best_loss):
            best_f1, best_loss = vf, vl
            best_sd = {k: v.detach().cpu().clone() for k, v in ema.module.state_dict().items()}

    assert best_sd is not None
    model.load_state_dict(best_sd, strict=True)
    _inductive_update_bn(tr_ev_loader, model, device)
    model.eval()

    t_ext = time.perf_counter()
    tr_ext = extract_d4_fp32(model, tr_ev_loader, device, use_d4=True)
    va_ext = extract_d4_fp32(model, va_loader, device, use_d4=True)
    va_acc = float(np.mean(va_ext["logits"].argmax(-1) == y_va))
    va_f1 = float(f1_score(y_va, va_ext["logits"].argmax(-1), average="macro", zero_division=0))
    print(
        f"  [{cfg.model_key}] Post-BN fp32 8xD4 extracted in {time.perf_counter()-t_ext:.1f}s | "
        f"val_D4_acc={va_acc:.4f} val_D4_f1={va_f1:.4f}",
        flush=True,
    )
    return model, tr_ext, va_ext, n_inf


def _train_kd_student(
    cfg: ModelRunConfig,
    teacher: BaseCompactNet,
    teacher_cfg: ModelRunConfig,
    kd_cfg: KDConfig,
    train_images: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    y_tr: np.ndarray,
    y_va: np.ndarray,
    device: torch.device,
    seed: int = 42,
    ft_epochs_override: int | None = None,
) -> tuple[BaseCompactNet, dict[str, np.ndarray], dict[str, np.ndarray], int]:
    """Online Relational + Embedding + Logit Knowledge Distillation into a <= 5M compliant student."""
    seed_everything(seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    dl_kw = dict(num_workers=cfg.num_workers, pin_memory=(device.type == "cuda"), persistent_workers=(cfg.num_workers > 0))
    g = torch.Generator().manual_seed(seed)

    dual_tr_ds = DualNormGalaxyDataset(
        train_images, tr_idx, y_tr, img_size=cfg.img_size,
        teacher_mean=teacher_cfg.mean, teacher_std=teacher_cfg.std,
        student_mean=cfg.mean, student_std=cfg.std, train=True,
    )
    dual_va_ds = DualNormGalaxyDataset(
        train_images, va_idx, y_va, img_size=cfg.img_size,
        teacher_mean=teacher_cfg.mean, teacher_std=teacher_cfg.std,
        student_mean=cfg.mean, student_std=cfg.std, train=False,
    )
    tr_loader = DataLoader(dual_tr_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True, generator=g, **dl_kw)
    va_kd_loader = DataLoader(dual_va_ds, batch_size=cfg.eval_batch_size, shuffle=False, **dl_kw)

    ev_tf = make_eval_transform(cfg.img_size, cfg.in_chans, cfg.mean, cfg.std, cfg.asinh_alpha)
    tr_ev_loader = DataLoader(GalaxyDataset(train_images, tr_idx, ev_tf, y_tr), batch_size=cfg.eval_batch_size, shuffle=False, **dl_kw)
    va_ev_loader = DataLoader(GalaxyDataset(train_images, va_idx, ev_tf, y_va), batch_size=cfg.eval_batch_size, shuffle=False, **dl_kw)

    student = build_model(
        cfg.model_key, num_classes=len(KNOWN_CLASSES), pretrained=True, kd_teacher_dim=teacher.num_features
    ).to(device)
    n_inf = student.count_inference_elements()
    if n_inf > MAX_INFERENCE_PARAMS:
        raise RuntimeError(f"Student {cfg.model_key} exceeds 5M cap: {n_inf:,}")

    ft_epochs = ft_epochs_override if ft_epochs_override is not None else cfg.ft_epochs
    print(
        f"\n=== [distill:{cfg.model_key}] inf_elements={n_inf:,}/{MAX_INFERENCE_PARAMS:,} | dim={student.num_features}<-{teacher.num_features} | "
        f"LP={cfg.lp_epochs} FT={ft_epochs} lr={cfg.ft_lr:.1e} llrd={cfg.llrd} l2sp={cfg.l2sp_weight:.1e} | "
        f"KD(ce={kd_cfg.w_ce},kd={kd_cfg.w_kd}@T={kd_cfg.kd_temp},cos={kd_cfg.w_cos},ctr={kd_cfg.w_ctr},rel={kd_cfg.w_rel}) ===",
        flush=True,
    )

    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    crit_ce = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    t_kd = kd_cfg.kd_temp

    # Stage A: LP Warmup of student head + KD projectors (backbone frozen, BN protected)
    if cfg.lp_epochs > 0:
        student.freeze_backbone()
        for mod in (student.kd_proj_f, student.kd_proj_c):
            if mod is not None:
                for p in mod.parameters():
                    p.requires_grad = True
        lp_params = [p for p in student.parameters() if p.requires_grad]
        lp_opt = torch.optim.AdamW(lp_params, lr=cfg.lp_lr, weight_decay=1e-2)
        for ep in range(1, cfg.lp_epochs + 1):
            t0 = time.perf_counter()
            student.train()
            bns_lp = student.set_bn_eval()
            r_tot, n_s = 0.0, 0
            for xt, xs, labels in tr_loader:
                xt, xs, labels = xt.to(device, non_blocking=True), xs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                lp_opt.zero_grad(set_to_none=True)
                with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    et, etc, zt = teacher.forward_multilayer(xt)
                et_f, etc_f, zt_f = et.float(), etc.float(), zt.float()
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    es, esc, zs = student.forward_multilayer(xs)
                es_f, esc_f, zs_f = es.float(), esc.float(), zs.float()
                ce = crit_ce(zs_f, labels)
                kd = F.kl_div(F.log_softmax(zs_f / t_kd, -1), F.softmax(zt_f / t_kd, -1), reduction="batchmean") * (t_kd * t_kd)
                assert student.kd_proj_f is not None and student.kd_proj_c is not None
                l_cos = (1.0 - F.cosine_similarity(student.kd_proj_f(es_f), et_f, dim=-1)).mean()
                l_ctr = (1.0 - F.cosine_similarity(student.kd_proj_c(esc_f), etc_f, dim=-1)).mean()
                loss = kd_cfg.w_ce * ce + kd_cfg.w_kd * kd + kd_cfg.w_cos * l_cos + kd_cfg.w_ctr * l_ctr
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.step(lp_opt)
                    scaler.update()
                else:
                    loss.backward()
                    lp_opt.step()
                r_tot += float(loss.item()) * len(labels)
                n_s += len(labels)
            student.restore_bn_train(bns_lp)
            vl, va, vf = _eval_kd_val_fast(student, teacher, va_kd_loader, kd_cfg, device, use_amp, amp_dtype)
            print(f"  [{cfg.model_key}:LP] Ep {ep:02d}/{cfg.lp_epochs:02d} ({time.perf_counter()-t0:4.1f}s) | loss={r_tot/max(1,n_s):.4f} | val_kdce={vl:.4f} | val_acc={va:.4f} | val_f1={vf:.4f}", flush=True)

    # Stage B: Full Relational + Embedding + Logit Distillation
    student.unfreeze_all()
    anchor = L2SPAnchor(student.backbone, lambda_sp=cfg.l2sp_weight)
    groups = student.get_llrd_param_groups(cfg.ft_lr, cfg.weight_decay, cfg.llrd, head_weight_decay=0.05)
    opt = torch.optim.AdamW(groups, fused=True) if device.type == "cuda" else torch.optim.AdamW(groups)
    base_lrs = [pg["lr"] for pg in opt.param_groups]
    ema = ModelEMA(student, decay=cfg.ema_decay)

    total_steps = len(tr_loader) * ft_epochs
    warmup_steps = len(tr_loader) * cfg.warmup_epochs
    gstep = 0
    best_f1, best_loss, best_sd = -1.0, float("inf"), None

    for ep in range(1, ft_epochs + 1):
        t0 = time.perf_counter()
        student.train()
        r_ce = r_kd = r_cos = r_ctr = r_rel = r_sp = 0.0
        n_s = 0

        for xt, xs, labels in tr_loader:
            xt = xt.to(device, non_blocking=True)
            xs = xs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)

            with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                et, etc, zt = teacher.forward_multilayer(xt)
            et_f, etc_f, zt_f = et.float(), etc.float(), zt.float()

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                es, esc, zs = student.forward_multilayer(xs)
            es_f, esc_f, zs_f = es.float(), esc.float(), zs.float()

            # 1. Hard CE + 2. Soft Logit KD
            ce = crit_ce(zs_f, labels)
            kd = F.kl_div(F.log_softmax(zs_f / t_kd, dim=-1), F.softmax(zt_f / t_kd, dim=-1), reduction="batchmean") * (t_kd * t_kd)

            # 3. Cosine Embedding Alignment (global + center crop via training-only linear projectors)
            assert student.kd_proj_f is not None and student.kd_proj_c is not None
            l_cos = (1.0 - F.cosine_similarity(student.kd_proj_f(es_f), et_f, dim=-1)).mean()
            l_ctr = (1.0 - F.cosine_similarity(student.kd_proj_c(esc_f), etc_f, dim=-1)).mean()

            # 4. Relational Cosine-Gram Similarity Distillation (preserves pairwise angular/Maha manifold!)
            us = F.normalize(es_f - es_f.mean(dim=0, keepdim=True), dim=-1)
            ut = F.normalize(et_f - et_f.mean(dim=0, keepdim=True), dim=-1)
            l_rel = F.mse_loss(us @ us.T, ut @ ut.T)

            sp = anchor.loss() if cfg.l2sp_weight > 0.0 else ce.new_zeros(())
            loss = (
                kd_cfg.w_ce * ce
                + kd_cfg.w_kd * kd
                + kd_cfg.w_cos * l_cos
                + kd_cfg.w_ctr * l_ctr
                + kd_cfg.w_rel * l_rel
                + sp
            )

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.grad_clip_norm)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.grad_clip_norm)
                opt.step()

            mult = _cosine_lr_mult(gstep, total_steps, warmup_steps)
            for pg, blr in zip(opt.param_groups, base_lrs):
                pg["lr"] = blr * mult
            gstep += 1
            ema.update(student)

            bs = len(labels)
            r_ce += float(ce.item()) * bs
            r_kd += float(kd.item()) * bs
            r_cos += float(l_cos.item()) * bs
            r_ctr += float(l_ctr.item()) * bs
            r_rel += float(l_rel.item()) * bs
            r_sp += float(sp.item()) * bs
            n_s += bs

        vl, va, vf = _eval_kd_val_fast(ema.module, teacher, va_kd_loader, kd_cfg, device, use_amp, amp_dtype)
        print(
            f"  [{cfg.model_key}:KD] Ep {ep:02d}/{ft_epochs:02d} ({time.perf_counter()-t0:4.1f}s) | "
            f"ce={r_ce/n_s:.3f} kd={r_kd/n_s:.3f} cos={r_cos/n_s:.3f} ctr={r_ctr/n_s:.3f} rel={r_rel/n_s:.4f} sp={r_sp/n_s:.3f} | "
            f"val_kdce={vl:.4f} | val_acc={va:.4f} | val_f1={vf:.4f}",
            flush=True,
        )
        if vf > best_f1 or (vf == best_f1 and vl < best_loss):
            best_f1, best_loss = vf, vl
            best_sd = {k: v.detach().cpu().clone() for k, v in ema.module.state_dict().items()}

    assert best_sd is not None
    student.load_state_dict(best_sd, strict=True)
    _inductive_update_bn(tr_ev_loader, student, device)
    student.eval()

    t_ext = time.perf_counter()
    tr_ext = extract_d4_fp32(student, tr_ev_loader, device, use_d4=True)
    va_ext = extract_d4_fp32(student, va_ev_loader, device, use_d4=True)
    va_acc = float(np.mean(va_ext["logits"].argmax(-1) == y_va))
    va_f1 = float(f1_score(y_va, va_ext["logits"].argmax(-1), average="macro", zero_division=0))
    print(
        f"  [{cfg.model_key}] Post-BN fp32 8xD4 extracted in {time.perf_counter()-t_ext:.1f}s | "
        f"val_D4_acc={va_acc:.4f} val_D4_f1={va_f1:.4f}",
        flush=True,
    )
    return student, tr_ext, va_ext, n_inf


def _export_student_run(
    run_name: str,
    cfg: ModelRunConfig,
    model: BaseCompactNet,
    n_inf: int,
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
    ood_cfg = OODConfig()
    run_wdir = weights_dir / run_name
    run_wdir.mkdir(parents=True, exist_ok=True)
    sd = model.export_inference_state_dict(allow_teacher=False)  # Hard <=5M assertion & strips kd_proj_*!
    w_path = run_wdir / cfg.filename
    save_safetensors_torch(sd, str(w_path), metadata={"run_name": run_name, "elements": str(n_inf)})

    spec = {
        "model_key": cfg.model_key, "filename": cfg.filename,
        "img_size": cfg.img_size, "in_chans": cfg.in_chans,
        "mean": cfg.mean, "std": cfg.std, "asinh_alpha": cfg.asinh_alpha,
        "logit_weight": 1.0, "ood_weight": ood_cfg.solo_norm5_w,
    }
    bank_info = fit_and_save_v2_bank(
        bank_path=run_wdir / "train_bank.safetensors",
        run_name=run_name,
        model_specs=[spec],
        per_model_train={cfg.model_key: tr_ext},
        per_model_val={cfg.model_key: va_ext},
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
        tr_f=tr_ext["emb_final"], tr_c=tr_ext["emb_ctr"], tr_y=y_tr, tr_a=train_astro[tr_idx],
        va_f=va_ext["emb_final"], va_c=va_ext["emb_ctr"], va_lg=va_ext["logits"], va_y=y_va, va_a=train_astro[va_idx],
    )
    print(
        f"[{run_name}] Exported {w_path} ({n_inf:,}/{MAX_INFERENCE_PARAMS:,} elems, PASS) + train_bank.safetensors | "
        f"T={bank_info['temperatures'][cfg.model_key]:.3f} tau={bank_info['tau']:+.4f} @ q={ood_cfg.default_id_quantile}",
        flush=True,
    )


def run_teacher_cnx_nano(args: argparse.Namespace, train_df, train_images, train_astro, device: torch.device) -> None:
    ood_cfg = OODConfig()
    cfg = TEACHER_CNX_NANO_CFG
    tr_idx, va_idx = build_holdout_split(train_df, ood_cfg.val_ratio, ood_cfg.seed)
    all_y = train_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    y_tr, y_va = all_y[tr_idx], all_y[va_idx]

    model, tr_ext, va_ext, n_inf = _train_l2sp_clean(
        cfg, train_images, tr_idx, va_idx, y_tr, y_va, device,
        seed=ood_cfg.seed, ft_epochs_override=args.epochs,
    )

    # Teacher stays STRICTLY in outputs/teacher/ (NEVER weights/!)
    t_dir = args.outputs_dir / "teacher"
    t_dir.mkdir(parents=True, exist_ok=True)
    sd = model.export_inference_state_dict(allow_teacher=True)
    w_path = t_dir / cfg.filename
    save_safetensors_torch(sd, str(w_path), metadata={"run_name": "teacher_cnx_nano", "elements": str(n_inf)})

    spec = {
        "model_key": cfg.model_key, "filename": cfg.filename,
        "img_size": cfg.img_size, "in_chans": cfg.in_chans,
        "mean": cfg.mean, "std": cfg.std, "asinh_alpha": cfg.asinh_alpha,
        "logit_weight": 1.0, "ood_weight": ood_cfg.solo_norm5_w,
    }
    bank_info = fit_and_save_v2_bank(
        bank_path=t_dir / "teacher_bank.safetensors",
        run_name="teacher_cnx_nano",
        model_specs=[spec],
        per_model_train={cfg.model_key: tr_ext},
        per_model_val={cfg.model_key: va_ext},
        train_labels=y_tr,
        val_labels=y_va,
        train_astro=train_astro[tr_idx],
        val_astro=train_astro[va_idx],
        cfg=ood_cfg,
    )
    np.savez(
        t_dir / "analysis_cache_fp32.npz",
        tr_f=tr_ext["emb_final"], tr_c=tr_ext["emb_ctr"], tr_y=y_tr, tr_a=train_astro[tr_idx],
        va_f=va_ext["emb_final"], va_c=va_ext["emb_ctr"], va_lg=va_ext["logits"], va_y=y_va, va_a=train_astro[va_idx],
    )
    print(
        f"[teacher_cnx_nano] Saved training-only teacher -> {w_path} ({n_inf:,} elems, NOT in weights/) | "
        f"T={bank_info['temperatures'][cfg.model_key]:.3f} tau={bank_info['tau']:+.4f}",
        flush=True,
    )


def _load_frozen_teacher(outputs_dir: Path, device: torch.device) -> BaseCompactNet:
    t_path = outputs_dir / "teacher" / TEACHER_CNX_NANO_CFG.filename
    if not t_path.is_file():
        raise FileNotFoundError(f"Trained teacher checkpoint not found: {t_path}. Run `--run teacher_cnx_nano` first.")
    teacher = build_model(TEACHER_CNX_NANO_CFG.model_key, num_classes=len(KNOWN_CLASSES), pretrained=False)
    sd = load_safetensors_torch(str(t_path), device="cpu")
    teacher.load_inference_state_dict(sd)
    return teacher.to(device).eval()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Strictly test-free ConvNeXt-Nano Teacher -> <=5M Relational KD Trainer.")
    p.add_argument(
        "--run",
        type=str,
        required=True,
        choices=["teacher_cnx_nano", "zoobot_e0_l2sp", "zoobot_e0_kd", "femto_kd"],
    )
    p.add_argument("--epochs", type=int, default=None, help="Optional FT epoch override.")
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

    ood_cfg = OODConfig()
    tr_idx, va_idx = build_holdout_split(train_df, ood_cfg.val_ratio, ood_cfg.seed)
    all_y = train_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    y_tr, y_va = all_y[tr_idx], all_y[va_idx]

    if args.run == "teacher_cnx_nano":
        run_teacher_cnx_nano(args, train_df, train_images, train_astro, device)
    elif args.run == "zoobot_e0_l2sp":
        cfg = ZOOBOT_E0_L2SP_CFG
        model, tr_ext, va_ext, n_inf = _train_l2sp_clean(
            cfg, train_images, tr_idx, va_idx, y_tr, y_va, device, seed=ood_cfg.seed, ft_epochs_override=args.epochs
        )
        _export_student_run("zoobot_e0_l2sp", cfg, model, n_inf, tr_ext, va_ext, y_tr, y_va, train_astro, tr_idx, va_idx, args.weights_dir, args.outputs_dir)
    elif args.run == "zoobot_e0_kd":
        teacher = _load_frozen_teacher(args.outputs_dir, device)
        cfg = ZOOBOT_E0_KD_CFG
        model, tr_ext, va_ext, n_inf = _train_kd_student(
            cfg, teacher, TEACHER_CNX_NANO_CFG, KDConfig(), train_images, tr_idx, va_idx, y_tr, y_va, device,
            seed=ood_cfg.seed, ft_epochs_override=args.epochs,
        )
        _export_student_run("zoobot_e0_kd", cfg, model, n_inf, tr_ext, va_ext, y_tr, y_va, train_astro, tr_idx, va_idx, args.weights_dir, args.outputs_dir)
    elif args.run == "femto_kd":
        teacher = _load_frozen_teacher(args.outputs_dir, device)
        cfg = FEMTO_KD_CFG
        model, tr_ext, va_ext, n_inf = _train_kd_student(
            cfg, teacher, TEACHER_CNX_NANO_CFG, KDConfig(), train_images, tr_idx, va_idx, y_tr, y_va, device,
            seed=ood_cfg.seed + 100, ft_epochs_override=args.epochs,
        )
        _export_student_run("femto_kd", cfg, model, n_inf, tr_ext, va_ext, y_tr, y_va, train_astro, tr_idx, va_idx, args.weights_dir, args.outputs_dir)

    print(f"\n[train] Completed {args.run} in {(time.perf_counter()-t0)/60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
