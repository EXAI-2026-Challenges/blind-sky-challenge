"""Unified compact OSR trainer (--run {femto_max,femto_synth,femto_clean,ens_hybrid}, --mode {loco,stratified,full}).

Implements LP-FT + LLRD + EMA + SupCon + NPOS + Physics Aux + VICReg + ViPER (+ optional pixel OE),
8-view D4 multi-layer fp32 extraction, 3-block LOCO optimizer, strict <=5M param cap, and exempt bank export.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any

# Auto-enable offline HF cache mode if already populated
_HF_HUB_DIR = Path(__file__).resolve().parent / "cache" / "_hf_cache" / "hub"
if _HF_HUB_DIR.is_dir() and any(_HF_HUB_DIR.iterdir()):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
from safetensors.torch import save_file as save_safetensors_torch
from sklearn.metrics import f1_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from astro_features import ASTRO_DIM, AstroFeatureScaler, extract_astro_batch
from config import (
    BackboneSpec,
    CLASS_TO_IDX,
    DEFAULT_CACHE_DIR,
    DEFAULT_DATA_DIR,
    DEFAULT_OUTPUTS_DIR,
    DEFAULT_WEIGHTS_DIR,
    KNOWN_CLASSES,
    MAX_INFERENCE_PARAMS,
    OODConfig,
    RUN_PRESETS,
    RunPreset,
    get_preset,
)
from data import (
    GalaxyDataset,
    build_holdout_split,
    build_loco_folds,
    build_stratified_folds,
    get_d4_views,
    load_or_build_image_cache,
    load_train_df,
    make_eval_transform,
    make_train_transform,
    synthesize_physics_oe_batch,
)
from models import CompactGalaxyNet, ModelEMA, NPOSBoundarySynthesizer, SupConLoss, VICRegLoss
from ood_scoring import (
    ALL_COMPUTED_SIGNALS,
    DEFAULT_BLOCK_WEIGHTS_ENS,
    DEFAULT_BLOCK_WEIGHTS_SINGLE,
    CompactOODDetector,
    RankProbitCalibrator,
    build_semantic_blocks,
    cross_model_disagreement,
    evaluate_loco_fold,
    fit_temperature,
    optimize_loco_block_fusion,
    run_ood_sign_assertions,
    save_train_bank,
    softmax_np,
)


def setup_hardware() -> torch.device:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        return torch.device("cuda")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _cosine_lr_mult(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.01) -> float:
    if total_steps <= 1:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    p = min(max(float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)), 0.0), 1.0)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * p))


def _make_adamw(groups: list[dict[str, Any]], device: torch.device) -> torch.optim.Optimizer:
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(groups, fused=True)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(groups)


@torch.inference_mode()
def evaluate_val_fast(
    model: CompactGalaxyNet,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
    amp_dtype: torch.dtype,
    use_amp: bool,
    channels_last: bool,
) -> tuple[float, float, float]:
    model.eval()
    lgs, ys = [], []
    for imgs, labels, _ in loader:
        imgs = imgs.to(device, non_blocking=True)
        if channels_last:
            imgs = imgs.to(memory_format=torch.channels_last)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            _, lg = model.forward_features_and_logits(imgs)
        lgs.append(lg.float().cpu())
        ys.append(labels)
    lc = torch.cat(lgs, 0)
    yc = torch.cat(ys, 0)
    loss = float(F.cross_entropy(lc, yc).item())
    preds = lc.argmax(-1).numpy()
    yt = yc.numpy()
    return loss, float(np.mean(preds == yt)), float(f1_score(yt, preds, labels=list(range(num_classes)), average="macro", zero_division=0))


@torch.inference_mode()
def extract_d4_multilayer(
    model: CompactGalaxyNet,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    channels_last: bool,
    use_d4: bool = True,
) -> dict[str, np.ndarray]:
    """Batched GPU 8-view D4 extraction in deterministic fp32 (matches predict.py precision exactly)."""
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
    efs, ems, lgs, ys = [], [], [], []
    try:
        for batch in loader:
            imgs = batch[0].to(device, non_blocking=True)
            if len(batch) == 3:
                ys.append(batch[1].numpy())
            if channels_last:
                imgs = imgs.to(memory_format=torch.channels_last)
            if use_d4:
                views = get_d4_views(imgs)
                ef_s = em_s = lg_s = None
                for v in views:
                    if channels_last:
                        v = v.contiguous(memory_format=torch.channels_last)
                    ef, em, lg = model.forward_multilayer(v)
                    ef_f, em_f, lg_f = ef.float(), em.float(), lg.float()
                    ef_s = ef_f if ef_s is None else (ef_s + ef_f)
                    em_s = em_f if em_s is None else (em_s + em_f)
                    lg_s = lg_f if lg_s is None else (lg_s + lg_f)
                assert ef_s is not None and em_s is not None and lg_s is not None
                efs.append((ef_s * 0.125).cpu().numpy())
                ems.append((em_s * 0.125).cpu().numpy())
                lgs.append((lg_s * 0.125).cpu().numpy())
            else:
                ef, em, lg = model.forward_multilayer(imgs)
                efs.append(ef.float().cpu().numpy())
                ems.append(em.float().cpu().numpy())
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
        "emb_mid": np.concatenate(ems, 0).astype(np.float32),
        "logits": np.concatenate(lgs, 0).astype(np.float32),
    }
    if ys:
        out["labels"] = np.concatenate(ys, 0).astype(np.int64)
    return out


def _run_epochs(
    model: CompactGalaxyNet,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    epochs: int,
    warmup_epochs: int,
    grad_accum: int,
    num_classes: int,
    preset: RunPreset,
    spec: BackboneSpec,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    scaler: torch.amp.GradScaler,
    ema: ModelEMA | None,
    enable_aux: bool,
    stage_tag: str,
    train_astro_z: torch.Tensor | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    if epochs <= 0:
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, {}

    steps_per_ep = max(1, math.ceil(len(train_loader) / max(1, grad_accum)))
    total_steps = steps_per_ep * epochs
    warmup_steps = steps_per_ep * warmup_epochs
    base_lrs = [pg["lr"] for pg in optimizer.param_groups]

    ce_crit = nn.CrossEntropyLoss(label_smoothing=preset.label_smoothing)
    supcon_crit = SupConLoss(preset.supcon_temp) if (enable_aux and preset.supcon_weight > 0) else None
    vicreg_crit = VICRegLoss() if (enable_aux and preset.vicreg_weight > 0) else None
    npos_synth = (
        NPOSBoundarySynthesizer(num_classes, model.num_features, preset.npos_queue_per_class, preset.npos_k)
        if (enable_aux and preset.npos_weight > 0 and model.aux_npos_head is not None)
        else None
    )
    use_phys_aux = bool(enable_aux and preset.physics_aux_weight > 0 and model.aux_physics is not None and train_astro_z is not None)
    log_k = math.log(float(num_classes))

    best_f1, best_loss = -1.0, float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_metrics: dict[str, float] = {}
    gstep = 0

    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        r_ce = r_sc = r_np = r_ph = r_vr = r_vp = r_oe = 0.0
        n_samp = n_np = n_vp = n_oe = 0

        for step_i, (imgs, labels, local_idx) in enumerate(train_loader):
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if spec.channels_last:
                imgs = imgs.to(memory_format=torch.channels_last)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                emb, logits = model.forward_features_and_logits(imgs)
                ce = ce_crit(logits, labels)
                loss = ce

                sc_v = 0.0
                if supcon_crit is not None and model.aux_supcon is not None:
                    sc = supcon_crit(model.aux_supcon(emb), labels)
                    loss = loss + preset.supcon_weight * sc
                    sc_v = float(sc.item())

                ph_v = 0.0
                if use_phys_aux and model.aux_physics is not None and train_astro_z is not None:
                    tgt_a = train_astro_z[local_idx].to(device, non_blocking=True)
                    pred_a = model.aux_physics(emb.float())
                    ph = F.smooth_l1_loss(pred_a, tgt_a)
                    loss = loss + preset.physics_aux_weight * ph
                    ph_v = float(ph.item())

                vr_v = 0.0
                if vicreg_crit is not None:
                    vr = vicreg_crit(emb)
                    loss = loss + preset.vicreg_weight * vr
                    vr_v = float(vr.item())

                np_v = 0.0
                if npos_synth is not None and model.aux_npos_head is not None:
                    npos_synth.update(emb, labels)
                    if ep >= preset.npos_start_epoch:
                        v_ood = npos_synth.sample_virtual_ood(len(labels), device)
                        if v_ood is not None:
                            z_id = F.normalize(emb.float(), dim=-1)
                            s_id = model.aux_npos_head(z_id).squeeze(-1)
                            s_ood = model.aux_npos_head(v_ood).squeeze(-1)
                            np_loss = 0.5 * (
                                F.binary_cross_entropy_with_logits(s_id, torch.ones_like(s_id))
                                + F.binary_cross_entropy_with_logits(s_ood, torch.zeros_like(s_ood))
                            )
                            loss = loss + preset.npos_weight * np_loss
                            np_v = float(np_loss.item())
                            n_np += 1

                vp_v = 0.0
                if enable_aux and preset.use_viper and spec.is_vit and random.random() < preset.viper_prob:
                    k_sl = max(2, len(imgs) // 2)
                    vp_lg = model.forward_viper(imgs[:k_sl])
                    vp_loss = -F.log_softmax(vp_lg.float(), dim=-1).mean() - log_k
                    loss = loss + preset.viper_weight * vp_loss
                    vp_v = float(vp_loss.item())
                    n_vp += 1

                oe_v = 0.0
                if enable_aux and preset.use_pixel_oe and random.random() < preset.pixel_oe_prob:
                    k_sl = max(4, len(imgs) // 4)
                    oe_imgs = synthesize_physics_oe_batch(imgs[:k_sl].float()).to(imgs.dtype)
                    if spec.channels_last:
                        oe_imgs = oe_imgs.contiguous(memory_format=torch.channels_last)
                    _, oe_lg = model.forward_features_and_logits(oe_imgs)
                    oe_loss = -F.log_softmax(oe_lg.float(), dim=-1).mean() - log_k
                    loss = loss + preset.pixel_oe_weight * oe_loss
                    oe_v = float(oe_loss.item())
                    n_oe += 1

                loss_s = loss / float(grad_accum)

            if scaler.is_enabled():
                scaler.scale(loss_s).backward()
            else:
                loss_s.backward()

            bs = len(labels)
            r_ce += float(ce.item()) * bs
            r_sc += sc_v * bs
            r_ph += ph_v * bs
            r_vr += vr_v * bs
            r_np += np_v
            r_vp += vp_v
            r_oe += oe_v
            n_samp += bs

            if ((step_i + 1) % grad_accum == 0) or (step_i + 1 == len(train_loader)):
                mult = _cosine_lr_mult(gstep, total_steps, warmup_steps)
                for pg, blr in zip(optimizer.param_groups, base_lrs):
                    pg["lr"] = blr * mult
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), preset.grad_clip_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), preset.grad_clip_norm)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                gstep += 1
                if ema is not None:
                    ema.update(model)

        eval_m = ema.module if ema is not None else model
        v_loss, v_acc, v_f1 = evaluate_val_fast(eval_m, val_loader, device, num_classes, amp_dtype, use_amp, spec.channels_last)
        dt = time.perf_counter() - t0
        extra = ""
        if supcon_crit is not None:
            extra += f" | sc={r_sc/max(1,n_samp):.2f}"
        if use_phys_aux:
            extra += f" | phys={r_ph/max(1,n_samp):.3f}"
        if vicreg_crit is not None:
            extra += f" | vic={r_vr/max(1,n_samp):.2f}"
        if n_np > 0:
            extra += f" | np={r_np/n_np:.3f}"
        if n_vp > 0:
            extra += f" | vp={r_vp/n_vp:.3f}"
        if n_oe > 0:
            extra += f" | oe={r_oe/n_oe:.3f}"
        print(
            f"  [{stage_tag}] Ep {ep:02d}/{epochs:02d} ({dt:4.1f}s) | ce={r_ce/max(1,n_samp):.4f}{extra} | "
            f"val_loss={v_loss:.4f} | val_acc={v_acc:.4f} | val_f1={v_f1:.4f}",
            flush=True,
        )
        if v_f1 > best_f1 or (v_f1 == best_f1 and v_loss < best_loss):
            best_f1, best_loss = v_f1, v_loss
            best_state = {k: v.detach().cpu().clone() for k, v in eval_m.state_dict().items()}
            best_metrics = {"best_val_loss": v_loss, "best_val_acc": v_acc, "best_val_f1": v_f1, "best_epoch": float(ep)}

    assert best_state is not None
    return best_state, best_metrics


def train_single_backbone(
    preset: RunPreset,
    spec: BackboneSpec,
    images: np.ndarray,
    train_idx: np.ndarray,
    train_labels: np.ndarray,
    val_idx: np.ndarray,
    val_labels: np.ndarray,
    num_classes: int,
    lp_epochs: int,
    ft_epochs: int,
    seed: int,
    device: torch.device,
    train_astro_z: torch.Tensor | None = None,
    ood_idx: np.ndarray | None = None,
    num_workers: int = 6,
    eval_batch_size: int = 64,
    tag: str = "",
) -> tuple[CompactGalaxyNet, dict[str, np.ndarray], dict[str, Any]]:
    t0 = time.perf_counter()
    seed_everything(seed)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    tr_tf = make_train_transform(spec.img_size, spec.mean, spec.std, preset.use_asinh_6ch, preset.asinh_alpha, preset.artifact_aug_p)
    ev_tf = make_eval_transform(spec.img_size, spec.mean, spec.std, preset.use_asinh_6ch, preset.asinh_alpha)

    dl_kw = dict(num_workers=num_workers, pin_memory=(device.type == "cuda"), persistent_workers=(num_workers > 0))
    g = torch.Generator().manual_seed(seed)
    tr_loader = DataLoader(GalaxyDataset(images, train_idx, tr_tf, train_labels), batch_size=spec.batch_size, shuffle=True, drop_last=True, generator=g, **dl_kw)
    tr_ev_loader = DataLoader(GalaxyDataset(images, train_idx, ev_tf, train_labels), batch_size=eval_batch_size, shuffle=False, **dl_kw)
    va_loader = DataLoader(GalaxyDataset(images, val_idx, ev_tf, val_labels), batch_size=eval_batch_size, shuffle=False, **dl_kw)

    model = CompactGalaxyNet(
        spec=spec,
        num_classes=num_classes,
        head_type=preset.head_type,
        sub_centers=preset.sub_centers,
        cosine_scale=preset.cosine_scale,
        pretrained=True,
        with_aux_heads=(preset.supcon_weight > 0 or preset.npos_weight > 0 or preset.physics_aux_weight > 0),
        supcon_dim=preset.supcon_dim,
        astro_dim=ASTRO_DIM,
        with_physics_aux=(preset.physics_aux_weight > 0),
    ).to(device)
    if spec.channels_last:
        model = model.to(memory_format=torch.channels_last)

    n_inf = model.count_inference_params()
    print(
        f"\n=== [{tag}] {spec.timm_name} | inf_params={n_inf:,} | {spec.in_chans}ch | head={preset.head_type} | "
        f"supcon={preset.supcon_weight} npos={preset.npos_weight} phys={preset.physics_aux_weight} "
        f"vic={preset.vicreg_weight} viper={preset.use_viper and spec.is_vit} oe={preset.use_pixel_oe} ===",
        flush=True,
    )

    # Stage A: Linear Probe
    if lp_epochs > 0:
        model.freeze_backbone()
        lp_opt = _make_adamw(model.get_head_param_groups(spec.lp_lr, spec.weight_decay), device)
        lp_state, lp_m = _run_epochs(
            model, tr_loader, va_loader, lp_opt, lp_epochs, 0, spec.grad_accum, num_classes,
            preset, spec, device, use_amp, amp_dtype, scaler, ema=None, enable_aux=False, stage_tag=f"{tag}:LP",
        )
        model.load_state_dict(lp_state)
    else:
        lp_m = {}

    # Stage B: Full Fine-Tune
    model.unfreeze_all()
    ft_opt = _make_adamw(model.get_llrd_param_groups(spec.ft_lr, spec.weight_decay, spec.llrd), device)
    ema = ModelEMA(model, decay=preset.ema_decay)
    best_state, ft_m = _run_epochs(
        model, tr_loader, va_loader, ft_opt, ft_epochs, preset.warmup_epochs, spec.grad_accum, num_classes,
        preset, spec, device, use_amp, amp_dtype, scaler, ema=ema, enable_aux=True,
        stage_tag=f"{tag}:FT", train_astro_z=train_astro_z,
    )
    model.load_state_dict(best_state)
    model.eval()

    # Deterministic fp32 8-view D4 multi-layer extraction
    t_ext = time.perf_counter()
    tr_ext = extract_d4_multilayer(model, tr_ev_loader, device, amp_dtype, use_amp, spec.channels_last, use_d4=True)
    va_ext = extract_d4_multilayer(model, va_loader, device, amp_dtype, use_amp, spec.channels_last, use_d4=True)
    artifacts = {
        "train_emb_final": tr_ext["emb_final"],
        "train_emb_mid": tr_ext["emb_mid"],
        "train_logits": tr_ext["logits"],
        "train_labels": tr_ext["labels"],
        "val_emb_final": va_ext["emb_final"],
        "val_emb_mid": va_ext["emb_mid"],
        "val_logits": va_ext["logits"],
        "val_labels": va_ext["labels"],
    }
    if ood_idx is not None:
        ood_loader = DataLoader(
            GalaxyDataset(images, ood_idx, ev_tf, np.full(len(ood_idx), -1, dtype=np.int64)),
            batch_size=eval_batch_size, shuffle=False, **dl_kw,
        )
        ood_ext = extract_d4_multilayer(model, ood_loader, device, amp_dtype, use_amp, spec.channels_last, use_d4=True)
        artifacts["ood_emb_final"] = ood_ext["emb_final"]
        artifacts["ood_emb_mid"] = ood_ext["emb_mid"]
        artifacts["ood_logits"] = ood_ext["logits"]

    va_preds = artifacts["val_logits"].argmax(-1)
    va_acc = float(np.mean(va_preds == artifacts["val_labels"]))
    va_f1 = float(f1_score(artifacts["val_labels"], va_preds, labels=list(range(num_classes)), average="macro", zero_division=0))
    dt = time.perf_counter() - t0
    print(
        f"  [{tag}] fp32 8-view D4 extracted in {time.perf_counter()-t_ext:.1f}s (total {dt:.1f}s) | "
        f"final={tr_ext['emb_final'].shape[1]}d mid={tr_ext['emb_mid'].shape[1]}d | val_D4_acc={va_acc:.4f} val_D4_f1={va_f1:.4f}",
        flush=True,
    )
    meta = {
        "backbone": spec.name,
        "timm_name": spec.timm_name,
        "inference_params": n_inf,
        "val_d4_acc": va_acc,
        "val_d4_f1": va_f1,
        "lp_metrics": lp_m,
        "ft_metrics": ft_m,
        "elapsed_sec": dt,
    }
    return model, artifacts, meta


def _get_or_compute_train_astro(train_images: np.ndarray, cache_dir: Path) -> np.ndarray:
    p = cache_dir / "_decoded_images" / "train_astro_40d.npy"
    if p.is_file():
        arr = np.load(p)
        if len(arr) == len(train_images):
            return arr
    t0 = time.perf_counter()
    print(f"[astro] Extracting 40-D classical astrophysical descriptors for {len(train_images)} train images ...", flush=True)
    arr = extract_astro_batch(train_images, num_threads=8)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, arr)
    print(f"[astro] Cached 40-D descriptors -> {p} in {time.perf_counter()-t0:.1f}s", flush=True)
    return arr


def run_loco(args: argparse.Namespace, preset: RunPreset, train_df, train_images: np.ndarray, train_astro: np.ndarray, device: torch.device) -> None:
    splits = build_loco_folds(train_df, val_ratio=0.20, seed=args.seed)
    labels_str = train_df["label"].to_numpy()
    out_root = args.outputs_dir / preset.name / "loco"
    out_root.mkdir(parents=True, exist_ok=True)
    ood_cfg = OODConfig()
    model_names = [s.name for s in preset.backbones]

    lp_ep = args.lp_epochs if args.lp_epochs is not None else preset.loco_lp_epochs
    ft_ep = args.epochs if args.epochs is not None else preset.loco_ft_epochs

    fold_blocks: list[tuple[dict[str, np.ndarray], dict[str, np.ndarray]]] = []
    fold_raw_signals: list[dict[str, tuple[np.ndarray, np.ndarray]]] = []
    fold_meta: list[dict[str, Any]] = []

    for sp in splits:
        fold = sp["fold"]
        ood_cls = sp["ood_class"]
        known_cls = sp["known_classes"]
        c2i = {c: i for i, c in enumerate(known_cls)}
        tr_y = np.array([c2i[c] for c in labels_str[sp["train_idx"]]], dtype=np.int64)
        va_y = np.array([c2i[c] for c in labels_str[sp["val_id_idx"]]], dtype=np.int64)

        astro_scaler = AstroFeatureScaler.fit(train_astro[sp["train_idx"]])
        tr_astro_z = torch.from_numpy(astro_scaler.transform(train_astro[sp["train_idx"]]))

        arts_fold: dict[str, dict[str, np.ndarray]] = {}
        val_probs_all, ood_probs_all = [], []

        for spec in preset.backbones:
            fdir = out_root / f"fold_{fold}_{ood_cls}" / spec.name
            npz_path = fdir / "artifacts.npz"
            if args.resume and npz_path.is_file():
                with np.load(npz_path, allow_pickle=False) as d:
                    art = {k: d[k] for k in d.files}
                print(f"[loco] Loaded cached {npz_path}", flush=True)
            else:
                model, art, meta = train_single_backbone(
                    preset, spec, train_images, sp["train_idx"], tr_y, sp["val_id_idx"], va_y,
                    num_classes=len(known_cls), lp_epochs=lp_ep, ft_epochs=ft_ep,
                    seed=args.seed + fold, device=device, train_astro_z=tr_astro_z,
                    ood_idx=sp["val_ood_idx"], num_workers=args.num_workers,
                    tag=f"{preset.name}:loco_f{fold}_{ood_cls}:{spec.name}",
                )
                fdir.mkdir(parents=True, exist_ok=True)
                np.savez(npz_path, **art)
                with open(fdir / "meta.json", "w", encoding="utf-8") as f:
                    json.dump(meta, f, indent=2)
                del model
                torch.cuda.empty_cache()

            arts_fold[spec.name] = art
            temp = fit_temperature(art["val_logits"], art["val_labels"])
            val_probs_all.append(softmax_np(art["val_logits"], temp))
            ood_probs_all.append(softmax_np(art["ood_logits"], temp))

        ens_vp = np.mean(val_probs_all, axis=0)
        ens_op = np.mean(ood_probs_all, axis=0)
        id_preds = ens_vp.argmax(-1)
        ood_preds = ens_op.argmax(-1)

        per_m_vs, per_m_os = {}, {}
        for spec in preset.backbones:
            art = arts_fold[spec.name]
            det = CompactOODDetector(num_classes=len(known_cls), cfg=ood_cfg, fit_gmm=True).fit(
                art["train_emb_final"], art["train_emb_mid"], art["train_labels"],
                train_astro[sp["train_idx"]], astro_scaler=astro_scaler,
            )
            per_m_vs[spec.name] = det.score(art["val_emb_final"], art["val_emb_mid"], train_astro[sp["val_id_idx"]], id_preds)
            per_m_os[spec.name] = det.score(art["ood_emb_final"], art["ood_emb_mid"], train_astro[sp["val_ood_idx"]], ood_preds)

        dis_id = cross_model_disagreement(val_probs_all) if len(model_names) >= 2 else None
        dis_ood = cross_model_disagreement(ood_probs_all) if len(model_names) >= 2 else None
        id_b, ood_b, _ = build_semantic_blocks(per_m_vs, per_m_os, model_names, dis_id, dis_ood)
        fold_blocks.append((id_b, ood_b))

        # Collect per-signal diagnostics (including astro_maha_pcc_pred & gmm_pcc_l2!)
        raw_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for sk in ALL_COMPUTED_SIGNALS:
            id_p = [RankProbitCalibrator.fit(per_m_vs[m][sk]).transform(per_m_vs[m][sk]) for m in model_names]
            oo_p = [RankProbitCalibrator.fit(per_m_vs[m][sk]).transform(per_m_os[m][sk]) for m in model_names]
            raw_map[sk] = (np.mean(id_p, axis=0), np.mean(oo_p, axis=0))
        if dis_id is not None and dis_ood is not None:
            cal_d = RankProbitCalibrator.fit(dis_id)
            raw_map["ens_jsd_cal"] = (cal_d.transform(dis_id), cal_d.transform(dis_ood))
        for bk in id_b:
            raw_map[bk] = (id_b[bk], ood_b[bk])
        fold_raw_signals.append(raw_map)

        fold_meta.append({
            "fold": fold, "ood_class": ood_cls,
            "id_preds": id_preds, "id_labels": va_y, "ood_preds": ood_preds,
        })

    # Optimize constrained 3-block (+ B_disagree) fusion using trimmed-mean & median exact U×K
    opt_w, opt_q, opt_sum = optimize_loco_block_fusion(fold_blocks, fold_meta, num_known_classes=4, cfg=ood_cfg, agg_mode="trimmed_mean")
    med_w, med_q, med_sum = optimize_loco_block_fusion(fold_blocks, fold_meta, num_known_classes=4, cfg=ood_cfg, agg_mode="median")

    # Per-signal & per-block diagnostic table
    per_sig: dict[str, dict[str, float]] = {}
    print(f"\n=== [{preset.name}] Per-Signal & Semantic Block 5-Fold LOCO Summary (priors={ood_cfg.priors}, q in [{ood_cfg.q_min},{ood_cfg.q_max}]) ===")
    print(f"  {'Signal / Block':20s} | {'AUROC':>7s} | {'FPR@95':>7s} | {'Mean U*K':>8s} | {'Trim U*K':>8s} | {'Med U*K':>8s} | {'naos AUC':>8s} | {'vega AUC':>8s}")
    print("  " + "-" * 92)
    for k in list(fold_raw_signals[0].keys()):
        rows = [
            evaluate_loco_fold(
                fold_raw_signals[i][k][0], fold_raw_signals[i][k][1],
                fold_meta[i]["id_preds"], fold_meta[i]["id_labels"], fold_meta[i]["ood_preds"],
                4, ood_cfg.priors, ood_cfg.q_min, ood_cfg.q_max,
            )
            for i in range(len(fold_meta))
        ]
        uks = np.sort([r["best_multi_prior_score"] for r in rows])
        by_cls = {fold_meta[i]["ood_class"]: rows[i]["auroc"] for i in range(len(fold_meta))}
        sm = {
            "auroc": float(np.mean([r["auroc"] for r in rows])),
            "fpr95": float(np.mean([r["fpr95"] for r in rows])),
            "mean_uk": float(np.mean(uks)),
            "trimmed_uk": float(np.mean(uks[1:])),
            "median_uk": float(np.median(uks)),
            "naos_auroc": float(by_cls.get("naos", float("nan"))),
            "vega_auroc": float(by_cls.get("vega", float("nan"))),
        }
        per_sig[k] = sm
        print(
            f"  {k:20s} | {sm['auroc']:7.4f} | {sm['fpr95']:7.4f} | {sm['mean_uk']:8.4f} | "
            f"{sm['trimmed_uk']:8.4f} | {sm['median_uk']:8.4f} | {sm['naos_auroc']:8.4f} | {sm['vega_auroc']:8.4f}"
        )

    print(f"\n=== [{preset.name}] Constrained 3-Block LOCO Fusion Results ===")
    print(f"  Trimmed-Mean Opt: w={opt_w} | q*={opt_q:.3f} | Trim U*K={opt_sum['robust_multi_prior_score']:.4f} | Med U*K={opt_sum['median_multi_prior_score']:.4f} | Mean U*K={opt_sum['mean_multi_prior_score']:.4f} | AUROC={opt_sum['mean_auroc']:.4f}")
    print(f"  Median-Fold  Opt: w={med_w} | q*={med_q:.3f} | Med  U*K={med_sum['robust_multi_prior_score']:.4f} | Mean U*K={med_sum['mean_multi_prior_score']:.4f} | AUROC={med_sum['mean_auroc']:.4f}")

    fold_details = []
    print("\n  Per-Fold Breakdown (Trimmed-Mean Optimal Block Weights):")
    for i, fm in enumerate(fold_meta):
        si = sum(opt_w[k] * fold_blocks[i][0][k] for k in opt_w)
        so = sum(opt_w[k] * fold_blocks[i][1][k] for k in opt_w)
        r = evaluate_loco_fold(si, so, fm["id_preds"], fm["id_labels"], fm["ood_preds"], 4, ood_cfg.priors, ood_cfg.q_min, ood_cfg.q_max)
        fold_details.append({"fold": fm["fold"], "ood_class": fm["ood_class"], **r})
        print(f"    fold_{fm['fold']}_{fm['ood_class']:6s} | closed_acc={r['closed_acc']:.4f} | AUROC={r['auroc']:.4f} | FPR@95={r['fpr95']:.4f} | U*K={r['best_multi_prior_score']:.4f}")

    fusion_path = args.outputs_dir / preset.name / "loco_fusion.json"
    fusion_path.parent.mkdir(parents=True, exist_ok=True)
    with open(fusion_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "schema": "v4_3block",
                "run_name": preset.name,
                "block_weights": opt_w,
                "id_quantile": opt_q,
                "loco_summary": opt_sum,
                "median_opt_weights": med_w,
                "median_opt_quantile": med_q,
                "median_opt_summary": med_sum,
                "per_signal_summary": per_sig,
                "folds": fold_details,
            },
            f,
            indent=2,
        )
    print(f"[loco] Saved 3-block fusion config -> {fusion_path}", flush=True)


def run_full(args: argparse.Namespace, preset: RunPreset, train_df, train_images: np.ndarray, train_astro: np.ndarray, device: torch.device) -> None:
    """Train final <=5M compliant inference model(s) (Fold 0 Stratified 80/20 or holdout), export bank & weights."""
    if args.stratified_fold is not None:
        sp = build_stratified_folds(train_df, n_splits=5, seed=args.seed)[args.stratified_fold]
        tr_idx, va_idx = sp["train_idx"], sp["val_idx"]
        split_tag = f"strat_f{args.stratified_fold}"
    else:
        tr_idx, va_idx = build_holdout_split(train_df, val_ratio=args.val_ratio, seed=args.seed)
        split_tag = f"holdout_{int(round(args.val_ratio*100))}"

    all_y = train_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    lp_ep = args.lp_epochs if args.lp_epochs is not None else preset.lp_epochs
    ft_ep = args.epochs if args.epochs is not None else preset.ft_epochs
    ood_cfg = OODConfig()
    model_names = [s.name for s in preset.backbones]

    # Load LOCO-learned 3-block fusion config if available
    loco_path = args.fusion_config or (args.outputs_dir / preset.name / "loco_fusion.json")
    if loco_path.is_file():
        with open(loco_path, encoding="utf-8") as f:
            fcfg = json.load(f)
        if fcfg.get("schema") == "v4_3block":
            blk_weights = dict(fcfg["block_weights"])
            id_q = float(args.id_quantile) if args.id_quantile is not None else float(fcfg["id_quantile"])
            print(f"[full] Loaded 3-block LOCO config from {loco_path}: w={blk_weights}, q*={id_q:.3f}", flush=True)
        else:
            blk_weights = dict(DEFAULT_BLOCK_WEIGHTS_ENS if len(model_names) >= 2 else DEFAULT_BLOCK_WEIGHTS_SINGLE)
            id_q = float(args.id_quantile) if args.id_quantile is not None else ood_cfg.default_id_quantile
    else:
        blk_weights = dict(DEFAULT_BLOCK_WEIGHTS_ENS if len(model_names) >= 2 else DEFAULT_BLOCK_WEIGHTS_SINGLE)
        id_q = float(args.id_quantile) if args.id_quantile is not None else ood_cfg.default_id_quantile
        print(f"[full] Using default 3-block weights {blk_weights} (q*={id_q:.3f})", flush=True)

    weights_dir = args.weights_dir / preset.name
    weights_dir.mkdir(parents=True, exist_ok=True)
    astro_scaler = AstroFeatureScaler.fit(train_astro[tr_idx])
    tr_astro_z = torch.from_numpy(astro_scaler.transform(train_astro[tr_idx]))

    total_inf_params = 0
    arts_all: dict[str, dict[str, np.ndarray]] = {}
    temperatures: dict[str, float] = {}
    val_probs_all: list[np.ndarray] = []

    for spec in preset.backbones:
        model, art, meta = train_single_backbone(
            preset, spec, train_images, tr_idx, all_y[tr_idx], va_idx, all_y[va_idx],
            num_classes=len(KNOWN_CLASSES), lp_epochs=lp_ep, ft_epochs=ft_ep,
            seed=args.seed, device=device, train_astro_z=tr_astro_z,
            num_workers=args.num_workers, tag=f"{preset.name}:{split_tag}:{spec.name}",
        )
        sd = model.export_inference_state_dict()
        n_p = model.count_inference_params()
        total_inf_params += n_p
        w_path = weights_dir / f"{spec.name}.safetensors"
        save_safetensors_torch(sd, str(w_path), metadata={"run_name": preset.name, "backbone": spec.name, "params": str(n_p)})
        print(f"  [export] Saved {w_path} ({n_p:,} params) | val_D4_acc={meta['val_d4_acc']:.4f}", flush=True)

        temp = fit_temperature(art["val_logits"], art["val_labels"])
        temperatures[spec.name] = temp
        val_probs_all.append(softmax_np(art["val_logits"], temp))
        arts_all[spec.name] = art
        del model
        torch.cuda.empty_cache()

    if total_inf_params > MAX_INFERENCE_PARAMS:
        raise RuntimeError(f"COMPLIANCE FAILURE: total inference params {total_inf_params:,} > {MAX_INFERENCE_PARAMS:,}!")
    print(f"\n[compliance] Total inference neural network parameters = {total_inf_params:,} / {MAX_INFERENCE_PARAMS:,} (PASS)", flush=True)

    ens_vp = np.mean(val_probs_all, axis=0)
    va_preds = ens_vp.argmax(-1)
    va_acc = float(np.mean(va_preds == all_y[va_idx]))
    va_f1 = float(f1_score(all_y[va_idx], va_preds, average="macro", zero_division=0))
    print(f"[full:{preset.name}] ({split_tag}, N_val={len(va_idx)}) Ensemble Closed-Set Acc={va_acc:.4f} | Macro-F1={va_f1:.4f}", flush=True)

    per_model_val: dict[str, dict[str, np.ndarray]] = {}
    per_model_bank: dict[str, dict[str, np.ndarray]] = {}
    for spec in preset.backbones:
        art = arts_all[spec.name]
        det = CompactOODDetector(len(KNOWN_CLASSES), ood_cfg, fit_gmm=False).fit(
            art["train_emb_final"], art["train_emb_mid"], art["train_labels"],
            train_astro[tr_idx], astro_scaler=astro_scaler,
        )
        per_model_val[spec.name] = det.score(art["val_emb_final"], art["val_emb_mid"], train_astro[va_idx], va_preds)
        per_model_bank[spec.name] = {"emb_final": art["train_emb_final"], "emb_mid": art["train_emb_mid"]}

    dis_val = cross_model_disagreement(val_probs_all) if len(model_names) >= 2 else None
    val_blocks, _, calibrators = build_semantic_blocks(per_model_val, per_model_val, model_names, dis_val, dis_val)

    val_fused = np.zeros(len(va_idx), dtype=np.float64)
    used_w = 0.0
    for bk, bw in blk_weights.items():
        if bw > 0.0 and bk in val_blocks:
            val_fused += bw * val_blocks[bk]
            used_w += bw
    val_fused /= max(used_w, 1e-12)
    tau = float(np.quantile(val_fused, id_q))

    bank_path = weights_dir / "train_bank.safetensors"
    save_train_bank(
        bank_path=bank_path,
        run_name=preset.name,
        model_names=model_names,
        train_labels=all_y[tr_idx],
        train_astro=train_astro[tr_idx],
        astro_scaler=astro_scaler,
        per_model_bank=per_model_bank,
        temperatures=temperatures,
        block_weights=blk_weights,
        calibrators=calibrators,
        id_quantile=id_q,
        tau=tau,
    )
    out_eval = args.outputs_dir / preset.name / "full_val_diag.npz"
    out_eval.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_eval,
        val_fused=val_fused.astype(np.float32),
        val_labels=all_y[va_idx].astype(np.int64),
        val_preds=va_preds.astype(np.int64),
        tau=np.array([tau], dtype=np.float32),
        id_quantile=np.array([id_q], dtype=np.float32),
        closed_acc=np.array([va_acc], dtype=np.float32),
        closed_f1=np.array([va_f1], dtype=np.float32),
    )
    print(f"[full] Saved exempt 3-block bank -> {bank_path} ({bank_path.stat().st_size/1e6:.1f} MB) | tau={tau:+.4f} @ q={id_q:.3f}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compact Galaxy OSR Trainer (<=5M inference params, 3-block OOD).")
    p.add_argument("--run", type=str, required=True, choices=list(RUN_PRESETS.keys()))
    p.add_argument("--mode", type=str, required=True, choices=["loco", "full"])
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS_DIR)
    p.add_argument("--outputs-dir", type=Path, default=DEFAULT_OUTPUTS_DIR)
    p.add_argument("--fusion-config", type=Path, default=None)
    p.add_argument("--id-quantile", type=float, default=None)
    p.add_argument("--lp-epochs", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--stratified-fold", type=int, default=None, help="If set (e.g. 0), train on Fold k of 5-fold stratified split (80/20).")
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def main() -> None:
    run_ood_sign_assertions()
    args = parse_args()
    t0 = time.perf_counter()
    preset = get_preset(args.run)
    device = setup_hardware()
    print(f"[train] Preset={preset.name} | Mode={args.mode} | Device={device}\n  {preset.description}", flush=True)

    train_df = load_train_df(args.data_dir)
    train_images = load_or_build_image_cache(train_df, args.data_dir / "train", "train", cache_root=args.cache_dir)
    train_astro = _get_or_compute_train_astro(train_images, args.cache_dir)

    if args.mode == "loco":
        run_loco(args, preset, train_df, train_images, train_astro, device)
    else:
        run_full(args, preset, train_df, train_images, train_astro, device)

    print(f"\n[train] Completed {preset.name}:{args.mode} in {(time.perf_counter()-t0)/60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
