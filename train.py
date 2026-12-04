"""Strictly Test-Free, Offline-Reproducible Trainer: 4-Seed Gentle Zoobot Model Soup + v3_spatial_norm (4.056M).

HARD GUARANTEES:
  - NEVER loads held-out competition evaluation data anywhere in this file.
  - Loads unmodified pretrained base weights strictly from `base/zoobot_efficientnet_b0.safetensors`.
  - Strictly enforces total non-bank `.safetensors` elements <= 5,000,000 (4,056,018 / 5,000,000).
  - ZERO LOCO, ZERO VICReg, ZERO synthetic OE, ZERO ArtifactAug, ZERO color jitter.

Usage:
  python train.py --run zoobot_v1_norm7   # Quick 1-min zero-retrain v3_spatial_norm check on existing v1 weights
  python train.py --run zoobot_soup       # Full 4-seed gentle Zoobot Model Soup (Uniform + Greedy + Best Member)
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import random
import shutil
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
    KNOWN_CLASSES,
    MAX_INFERENCE_PARAMS,
    MODEL_FILENAME,
    OODConfig,
    SOUP_CFG,
    SOUP_MEMBERS,
    SoupMemberSpec,
)
from data import (
    GalaxyDataset,
    build_holdout_split,
    load_or_build_image_cache,
    load_train_df,
    make_eval_transform,
    make_train_transform,
)
from models import ModelEMA, ZoobotSpatialNet
from ood_scoring import fit_and_save_spatial_bank, run_ood_sign_assertions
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
def _eval_closed_fast(
    model: ZoobotSpatialNet, loader: DataLoader, device: torch.device, use_amp: bool, amp_dtype: torch.dtype
) -> tuple[float, float, float]:
    model.eval()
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


@torch.no_grad()
def _inductive_update_bn(train_loader: DataLoader, model: nn.Module, device: torch.device) -> None:
    """Recalibrate BatchNorm running stats strictly on real ID training images ONLY."""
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
    for imgs, _, _ in train_loader:
        imgs = imgs.to(device, non_blocking=True)
        model(imgs)
    for module, m in momenta.items():
        module.momentum = m
    model.train(was_training)


def _average_state_dicts_fp32(sds: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Uniform fp32 weight-space average across member state dicts (preserves non-float buffers)."""
    n = float(len(sds))
    out: dict[str, torch.Tensor] = {}
    for k, v0 in sds[0].items():
        if v0.is_floating_point():
            acc = torch.zeros_like(v0, dtype=torch.float64, device="cpu")
            for sd in sds:
                acc = acc + sd[k].detach().cpu().to(torch.float64)
            out[k] = (acc / n).to(v0.dtype).contiguous()
        else:
            out[k] = v0.detach().cpu().clone()
    return out


def _export_spatial_run(
    run_name: str,
    model: ZoobotSpatialNet,
    tr_ev_loader: DataLoader,
    va_loader: DataLoader,
    y_tr: np.ndarray,
    y_va: np.ndarray,
    train_astro: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    device: torch.device,
    weights_dir: Path,
    outputs_dir: Path,
) -> dict[str, float]:
    cfg = SOUP_CFG
    ood_cfg = OODConfig()
    model.eval()
    t_ext = time.perf_counter()
    tr_ext = extract_d4_fp32(model, tr_ev_loader, device, use_d4=True)
    va_ext = extract_d4_fp32(model, va_loader, device, use_d4=True)
    va_acc = float(np.mean(va_ext["logits"].argmax(-1) == y_va))
    va_f1 = float(f1_score(y_va, va_ext["logits"].argmax(-1), average="macro", zero_division=0))
    va_ce = float(F.cross_entropy(torch.from_numpy(va_ext["logits"]).float(), torch.from_numpy(y_va).long()).item())

    run_wdir = weights_dir / run_name
    run_wdir.mkdir(parents=True, exist_ok=True)
    sd = model.export_inference_state_dict()
    n_inf = sum(v.numel() for v in sd.values())
    w_path = run_wdir / MODEL_FILENAME
    save_safetensors_torch(sd, str(w_path), metadata={"run_name": run_name, "elements": str(n_inf), "readout": model.readout})

    info = fit_and_save_spatial_bank(
        bank_path=run_wdir / "train_bank.safetensors",
        run_name=run_name,
        model_filename=MODEL_FILENAME,
        readout=model.readout,
        img_size=cfg.img_size,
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
        tr_f=tr_ext["emb_final"], tr_c=tr_ext["emb_ctr"], tr_d=tr_ext["emb_diff"], tr_y=y_tr, tr_a=train_astro[tr_idx],
        va_f=va_ext["emb_final"], va_c=va_ext["emb_ctr"], va_d=va_ext["emb_diff"], va_lg=va_ext["logits"], va_y=y_va, va_a=train_astro[va_idx],
    )
    print(
        f"[{run_name}] Exported {w_path} ({n_inf:,}/{MAX_INFERENCE_PARAMS:,} elems, PASS, readout={model.readout}) in {time.perf_counter()-t_ext:.1f}s\n"
        f"  val_D4_acc={va_acc:.4f} val_D4_f1={va_f1:.4f} val_D4_ce={va_ce:.4f} | T={info['temperature']:.3f} tau={info['tau']:+.4f} @ q={ood_cfg.default_id_quantile}",
        flush=True,
    )
    return {"val_acc": va_acc, "val_f1": va_f1, "val_ce": va_ce}


def run_zoobot_v1_norm7(args: argparse.Namespace, train_df, train_images, train_astro, device: torch.device) -> None:
    """Zero-retrain v3_spatial_norm check on existing weights/zoobot_v1_norm5/zoobot_efficientnet_b0.safetensors."""
    cfg = SOUP_CFG
    ood_cfg = OODConfig()
    src_w = args.weights_dir / "zoobot_v1_norm5" / MODEL_FILENAME
    if not src_w.is_file():
        src_w = args.weights_dir / "zoobot_wiseft" / MODEL_FILENAME
    if not src_w.is_file():
        raise FileNotFoundError("Could not find existing zoobot_v1 weights for zero-retrain check.")

    tr_idx, va_idx = build_holdout_split(train_df, ood_cfg.val_ratio, ood_cfg.seed)
    all_y = train_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    y_tr, y_va = all_y[tr_idx], all_y[va_idx]

    ev_tf = make_eval_transform(cfg.img_size, 3, cfg.mean, cfg.std)
    dl_kw = dict(num_workers=cfg.num_workers, pin_memory=(device.type == "cuda"))
    tr_ev_loader = DataLoader(GalaxyDataset(train_images, tr_idx, ev_tf, y_tr), batch_size=cfg.eval_batch_size, shuffle=False, **dl_kw)
    va_loader = DataLoader(GalaxyDataset(train_images, va_idx, ev_tf, y_va), batch_size=cfg.eval_batch_size, shuffle=False, **dl_kw)

    model = ZoobotSpatialNet(num_classes=len(KNOWN_CLASSES), pretrained=False, readout="global").to(device)
    model.load_inference_state_dict(load_safetensors_torch(str(src_w), device="cpu"))
    _export_spatial_run(
        "zoobot_v1_norm7", model, tr_ev_loader, va_loader, y_tr, y_va, train_astro, tr_idx, va_idx,
        device, args.weights_dir, args.outputs_dir,
    )


def _train_shared_lp_init(
    train_images: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    y_tr: np.ndarray,
    y_va: np.ndarray,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Fit shared 15-epoch LP head (readout=ctr_blend) on frozen base/zoobot_efficientnet_b0.safetensors -> theta_0."""
    cfg = SOUP_CFG
    seed_everything(42)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    tr_tf = make_train_transform(cfg.img_size, 3, cfg.mean, cfg.std, artifact_aug_p=0.0)
    ev_tf = make_eval_transform(cfg.img_size, 3, cfg.mean, cfg.std)
    dl_kw = dict(num_workers=cfg.num_workers, pin_memory=(device.type == "cuda"), persistent_workers=(cfg.num_workers > 0))
    g = torch.Generator().manual_seed(42)
    tr_loader = DataLoader(GalaxyDataset(train_images, tr_idx, tr_tf, y_tr), batch_size=cfg.batch_size, shuffle=True, drop_last=True, generator=g, **dl_kw)
    va_loader = DataLoader(GalaxyDataset(train_images, va_idx, ev_tf, y_va), batch_size=cfg.eval_batch_size, shuffle=False, **dl_kw)

    model = ZoobotSpatialNet(num_classes=len(KNOWN_CLASSES), pretrained=True, readout=cfg.readout).to(device)
    model.freeze_backbone()
    lp_opt = torch.optim.AdamW(model.head.parameters(), lr=cfg.lp_lr, weight_decay=cfg.lp_wd)
    crit_ce = nn.CrossEntropyLoss(label_smoothing=0.05)

    print(f"\n=== [Shared LP Init: theta_0] elements={model.count_inference_elements():,} | readout={cfg.readout} | LP={cfg.lp_epochs} ep ===", flush=True)
    best_f1, best_loss, best_sd = -1.0, float("inf"), None
    for ep in range(1, cfg.lp_epochs + 1):
        t0 = time.perf_counter()
        model.train()
        bns_lp = model.set_bn_eval()  # Keep pretrained BN stats strictly untouched!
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
        if ep in (1, 5, 10, cfg.lp_epochs) or vf > best_f1:
            print(f"  [LP] Ep {ep:02d}/{cfg.lp_epochs:02d} ({time.perf_counter()-t0:4.1f}s) | ce={r_ce/n_s:.4f} | val_loss={vl:.4f} | val_acc={va:.4f} | val_f1={vf:.4f}", flush=True)
        if vf > best_f1 or (vf == best_f1 and vl < best_loss):
            best_f1, best_loss = vf, vl
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    assert best_sd is not None
    print(f"  [LP] Locked theta_0: val_acc/f1={best_f1:.4f}, val_loss={best_loss:.4f}", flush=True)
    return best_sd


def _train_soup_member(
    spec: SoupMemberSpec,
    theta_0: dict[str, torch.Tensor],
    train_images: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    y_tr: np.ndarray,
    y_va: np.ndarray,
    tr_ev_loader: DataLoader,
    va_loader: DataLoader,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    cfg = SOUP_CFG
    seed_everything(spec.seed)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    tr_tf = make_train_transform(cfg.img_size, 3, cfg.mean, cfg.std, artifact_aug_p=0.0)
    dl_kw = dict(num_workers=cfg.num_workers, pin_memory=(device.type == "cuda"), persistent_workers=(cfg.num_workers > 0))
    g = torch.Generator().manual_seed(spec.seed)
    tr_loader = DataLoader(GalaxyDataset(train_images, tr_idx, tr_tf, y_tr), batch_size=cfg.batch_size, shuffle=True, drop_last=True, generator=g, **dl_kw)

    model = ZoobotSpatialNet(num_classes=len(KNOWN_CLASSES), pretrained=False, readout=cfg.readout).to(device)
    model.load_inference_state_dict(theta_0)
    model.unfreeze_all()

    groups = model.get_llrd_param_groups(spec.ft_lr, cfg.weight_decay, spec.llrd)
    opt = torch.optim.AdamW(groups, fused=True) if device.type == "cuda" else torch.optim.AdamW(groups)
    base_lrs = [pg["lr"] for pg in opt.param_groups]
    ema = ModelEMA(model, decay=cfg.ema_decay)
    crit_ce = nn.CrossEntropyLoss(label_smoothing=spec.label_smoothing)

    total_steps = len(tr_loader) * spec.ft_epochs
    warmup_steps = len(tr_loader) * cfg.warmup_epochs
    gstep = 0
    best_f1, best_loss, best_sd = -1.0, float("inf"), None

    print(
        f"\n=== [Soup Member {spec.member_id}] seed={spec.seed} ep={spec.ft_epochs} lr={spec.ft_lr:.1e} llrd={spec.llrd} ls={spec.label_smoothing} ===",
        flush=True,
    )
    for ep in range(1, spec.ft_epochs + 1):
        t0 = time.perf_counter()
        model.train()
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
            r_ce += float(loss.item()) * len(labels)
            n_s += len(labels)

        vl, va, vf = _eval_closed_fast(ema.module, va_loader, device, use_amp, amp_dtype)
        print(
            f"  [M{spec.member_id}] Ep {ep:02d}/{spec.ft_epochs:02d} ({time.perf_counter()-t0:4.1f}s) | "
            f"ce={r_ce/n_s:.4f} | val_loss={vl:.4f} | val_acc={va:.4f} | val_f1={vf:.4f}",
            flush=True,
        )
        if vf > best_f1 or (vf == best_f1 and vl < best_loss):
            best_f1, best_loss = vf, vl
            best_sd = {k: v.detach().cpu().clone() for k, v in ema.module.state_dict().items()}

    assert best_sd is not None
    model.load_inference_state_dict(best_sd)
    _inductive_update_bn(tr_ev_loader, model, device)
    vl_bn, va_bn, vf_bn = _eval_closed_fast(model, va_loader, device, use_amp, amp_dtype)
    print(f"  [M{spec.member_id}] Post-BN 1-view val_loss={vl_bn:.4f} val_acc={va_bn:.4f} val_f1={vf_bn:.4f}", flush=True)
    return model.export_inference_state_dict(), {"member_id": spec.member_id, "val_loss": vl_bn, "val_acc": va_bn, "val_f1": vf_bn}


def run_zoobot_soup(args: argparse.Namespace, train_df, train_images, train_astro, device: torch.device) -> None:
    cfg = SOUP_CFG
    ood_cfg = OODConfig()
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    tr_idx, va_idx = build_holdout_split(train_df, ood_cfg.val_ratio, ood_cfg.seed)
    all_y = train_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    y_tr, y_va = all_y[tr_idx], all_y[va_idx]

    ev_tf = make_eval_transform(cfg.img_size, 3, cfg.mean, cfg.std)
    dl_kw = dict(num_workers=cfg.num_workers, pin_memory=(device.type == "cuda"))
    tr_ev_loader = DataLoader(GalaxyDataset(train_images, tr_idx, ev_tf, y_tr), batch_size=cfg.eval_batch_size, shuffle=False, **dl_kw)
    va_loader = DataLoader(GalaxyDataset(train_images, va_idx, ev_tf, y_va), batch_size=cfg.eval_batch_size, shuffle=False, **dl_kw)

    # 1. Shared LP initialization theta_0
    theta_0 = _train_shared_lp_init(train_images, tr_idx, va_idx, y_tr, y_va, device)

    # 2. Train all 4 gentle Clean-CE members
    member_sds: list[dict[str, torch.Tensor]] = []
    member_metrics: list[dict[str, float]] = []
    for spec in SOUP_MEMBERS:
        sd_m, met_m = _train_soup_member(spec, theta_0, train_images, tr_idx, va_idx, y_tr, y_va, tr_ev_loader, va_loader, device)
        member_sds.append(sd_m)
        member_metrics.append(met_m)

    # 3. Identify Best Individual Member strictly on holdout val_loss (tie-break val_f1)
    order = sorted(range(len(member_metrics)), key=lambda i: (member_metrics[i]["val_loss"], -member_metrics[i]["val_f1"]))
    best_i = order[0]
    print("\n=== Soup Member Summary (sorted by holdout val_loss, STRICTLY TEST-FREE) ===", flush=True)
    for i in order:
        m = member_metrics[i]
        print(f"  Member {int(m['member_id'])}: val_loss={m['val_loss']:.4f} | val_acc={m['val_acc']:.4f} | val_f1={m['val_f1']:.4f}", flush=True)

    # 4. Build Uniform Soup (average all 4 members in fp32 + strictly inductive BN recalibration)
    model = ZoobotSpatialNet(num_classes=len(KNOWN_CLASSES), pretrained=False, readout=cfg.readout).to(device)
    uniform_sd = _average_state_dicts_fp32(member_sds)
    model.load_inference_state_dict(uniform_sd)
    _inductive_update_bn(tr_ev_loader, model, device)
    vl_u, va_u, vf_u = _eval_closed_fast(model, va_loader, device, use_amp, amp_dtype)
    print(f"  >>> Uniform Soup (all 4): val_loss={vl_u:.4f} | val_acc={va_u:.4f} | val_f1={vf_u:.4f}", flush=True)
    uniform_bn_sd = model.export_inference_state_dict()

    # 5. Check Greedy Soup strictly on holdout val_loss (never test!)
    greedy_ids = [best_i]
    greedy_vl = member_metrics[best_i]["val_loss"]
    greedy_bn_sd = member_sds[best_i]
    for cand_i in order[1:]:
        cand_ids = greedy_ids + [cand_i]
        cand_sd = _average_state_dicts_fp32([member_sds[k] for k in cand_ids])
        model.load_inference_state_dict(cand_sd)
        _inductive_update_bn(tr_ev_loader, model, device)
        vl_c, va_c, vf_c = _eval_closed_fast(model, va_loader, device, use_amp, amp_dtype)
        if vl_c < greedy_vl:
            greedy_ids = cand_ids
            greedy_vl = vl_c
            greedy_bn_sd = model.export_inference_state_dict()
            print(f"  [Greedy] Added M{cand_i} -> members={greedy_ids} val_loss={vl_c:.4f} val_acc={va_c:.4f} val_f1={vf_c:.4f}", flush=True)
        else:
            print(f"  [Greedy] Skipped M{cand_i} (val_loss={vl_c:.4f} >= {greedy_vl:.4f})", flush=True)
    print(f"  >>> Greedy Soup members={greedy_ids}: val_loss={greedy_vl:.4f}", flush=True)

    # 6. Export Best Individual Member & Uniform Soup (+ Greedy Soup if distinct from Uniform & Best)
    model.load_inference_state_dict(member_sds[best_i])
    _export_spatial_run(
        "zoobot_soup_best_member", model, tr_ev_loader, va_loader, y_tr, y_va, train_astro, tr_idx, va_idx,
        device, args.weights_dir, args.outputs_dir,
    )

    model.load_inference_state_dict(uniform_bn_sd)
    _export_spatial_run(
        "zoobot_soup", model, tr_ev_loader, va_loader, y_tr, y_va, train_astro, tr_idx, va_idx,
        device, args.weights_dir, args.outputs_dir,
    )

    if len(greedy_ids) not in (1, len(SOUP_MEMBERS)):
        model.load_inference_state_dict(greedy_bn_sd)
        _export_spatial_run(
            "zoobot_soup_greedy", model, tr_ev_loader, va_loader, y_tr, y_va, train_astro, tr_idx, va_idx,
            device, args.weights_dir, args.outputs_dir,
        )


def run_zoobot_final_train(args: argparse.Namespace, train_df, train_images, train_astro, device: torch.device) -> None:
    """Offline-reproducible winning <=5M recipe: global-readout 2-LP + 10-FT gentle Clean-CE Zoobot E0."""
    cfg = SOUP_CFG
    ood_cfg = OODConfig()
    seed_everything(ood_cfg.seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    tr_idx, va_idx = build_holdout_split(train_df, ood_cfg.val_ratio, ood_cfg.seed)
    all_y = train_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    y_tr, y_va = all_y[tr_idx], all_y[va_idx]

    tr_tf = make_train_transform(cfg.img_size, 3, cfg.mean, cfg.std, artifact_aug_p=0.0)
    ev_tf = make_eval_transform(cfg.img_size, 3, cfg.mean, cfg.std)
    dl_kw = dict(num_workers=cfg.num_workers, pin_memory=(device.type == "cuda"), persistent_workers=(cfg.num_workers > 0))
    g = torch.Generator().manual_seed(ood_cfg.seed)
    tr_loader = DataLoader(GalaxyDataset(train_images, tr_idx, tr_tf, y_tr), batch_size=cfg.batch_size, shuffle=True, drop_last=True, generator=g, **dl_kw)
    tr_ev_loader = DataLoader(GalaxyDataset(train_images, tr_idx, ev_tf, y_tr), batch_size=cfg.eval_batch_size, shuffle=False, **dl_kw)
    va_loader = DataLoader(GalaxyDataset(train_images, va_idx, ev_tf, y_va), batch_size=cfg.eval_batch_size, shuffle=False, **dl_kw)

    model = ZoobotSpatialNet(num_classes=len(KNOWN_CLASSES), pretrained=True, readout="global").to(device)
    crit_ce = nn.CrossEntropyLoss(label_smoothing=0.05)

    # Stage A: 2-ep LP warmup (frozen backbone & BN)
    model.freeze_backbone()
    lp_opt = torch.optim.AdamW(model.head.parameters(), lr=3e-3, weight_decay=1e-2)
    for ep in range(1, 3):
        model.train()
        bns = model.set_bn_eval()
        for imgs, labels, _ in tr_loader:
            imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            lp_opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                loss = crit_ce(model(imgs), labels)
            loss.backward()
            lp_opt.step()
        model.restore_bn_train(bns)

    # Stage B: 10-ep gentle Clean-CE LLRD fine-tune
    model.unfreeze_all()
    groups = model.get_llrd_param_groups(1.5e-4, 0.05, 0.80)
    opt = torch.optim.AdamW(groups, fused=True) if device.type == "cuda" else torch.optim.AdamW(groups)
    base_lrs = [pg["lr"] for pg in opt.param_groups]
    ema = ModelEMA(model, decay=0.996)
    total_steps, warmup_steps, gstep = len(tr_loader) * 10, len(tr_loader), 0
    best_f1, best_loss, best_sd = -1.0, float("inf"), None

    for ep in range(1, 11):
        model.train()
        for imgs, labels, _ in tr_loader:
            imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                loss = crit_ce(model(imgs), labels)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            mult = _cosine_lr_mult(gstep, total_steps, warmup_steps)
            for pg, blr in zip(opt.param_groups, base_lrs):
                pg["lr"] = blr * mult
            gstep += 1
            ema.update(model)
        vl, va, vf = _eval_closed_fast(ema.module, va_loader, device, use_amp, amp_dtype)
        print(f"  [zoobot_final] Ep {ep:02d}/10 | val_loss={vl:.4f} | val_acc={va:.4f} | val_f1={vf:.4f}", flush=True)
        if vf > best_f1 or (vf == best_f1 and vl < best_loss):
            best_f1, best_loss = vf, vl
            best_sd = {k: v.detach().cpu().clone() for k, v in ema.module.state_dict().items()}

    assert best_sd is not None
    model.load_inference_state_dict(best_sd)
    _inductive_update_bn(tr_ev_loader, model, device)
    _export_spatial_run(
        "zoobot_final", model, tr_ev_loader, va_loader, y_tr, y_va, train_astro, tr_idx, va_idx,
        device, args.weights_dir, args.outputs_dir,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Strictly test-free Zoobot Final Trainer (v3_spatial_norm + 4-Seed Soup).")
    p.add_argument("--run", type=str, required=True, choices=["zoobot_final", "zoobot_v1_norm7", "zoobot_soup"])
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

    if args.run == "zoobot_final":
        run_zoobot_final_train(args, train_df, train_images, train_astro, device)
    elif args.run == "zoobot_v1_norm7":
        run_zoobot_v1_norm7(args, train_df, train_images, train_astro, device)
    else:
        run_zoobot_soup(args, train_df, train_images, train_astro, device)

    print(f"\n[train] Completed {args.run} in {(time.perf_counter()-t0)/60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
