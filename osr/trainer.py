"""High-speed AMP training loop (LP-FT + LLRD + EMA + SupCon + ViPER) and batched GPU 8-view D4 multi-layer extraction (v3)."""

from __future__ import annotations

import math
import os
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from osr.augmentations import get_d4_views, get_train_transform, get_val_transform
from osr.config import ModelSpec, TrainConfig
from osr.data import CachedGalaxyDataset
from osr.losses import SupConLoss
from osr.models import GalaxyBackbone, ModelEMA


def setup_hardware_speed() -> torch.device:
    """Configure TF32, cuDNN benchmark, and return active device."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        return torch.device("cuda")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_adamw(param_groups: list[dict[str, Any]], device: torch.device) -> torch.optim.Optimizer:
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(param_groups, fused=True)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(param_groups)


def _cosine_lr_multiplier(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.01) -> float:
    if total_steps <= 1:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.inference_mode()
def evaluate_closed_set(
    model: GalaxyBackbone,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
    use_amp: bool,
    amp_dtype: torch.dtype,
    channels_last: bool,
) -> tuple[float, float, float]:
    """Fast single-view validation evaluation returning (loss, acc, macro_f1)."""
    model.eval()
    all_logits: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []

    for images, labels, _ in loader:
        images = images.to(device, non_blocking=True)
        if channels_last:
            images = images.to(memory_format=torch.channels_last)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            _, logits = model.forward_features_and_logits(images)
        all_logits.append(logits.float().cpu())
        all_labels.append(labels)

    logits_cat = torch.cat(all_logits, dim=0)
    labels_cat = torch.cat(all_labels, dim=0)
    loss = float(F.cross_entropy(logits_cat, labels_cat).item())
    preds = logits_cat.argmax(dim=-1).numpy()
    y_true = labels_cat.numpy()
    acc = float(np.mean(preds == y_true))
    macro_f1 = float(
        f1_score(y_true, preds, labels=list(range(num_classes)), average="macro", zero_division=0)
    )
    return loss, acc, macro_f1


@torch.inference_mode()
def extract_multilayer_d4(
    model: GalaxyBackbone,
    loader: DataLoader,
    device: torch.device,
    use_d4_tta: bool,
    use_amp: bool,
    amp_dtype: torch.dtype,
    channels_last: bool,
) -> dict[str, np.ndarray]:
    """Batched GPU 8-view D4 multi-layer extraction returning 8-view mean (emb_final, emb_mid, logits)."""
    model.eval()
    all_emb_final: list[np.ndarray] = []
    all_emb_mid: list[np.ndarray] = []
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_ids: list[str] = []

    for batch in loader:
        if len(batch) == 3:
            images, labels, _ = batch
            all_labels.append(labels.numpy())
        else:
            images, ids = batch
            all_ids.extend(list(ids))

        images = images.to(device, non_blocking=True)
        if channels_last:
            images = images.to(memory_format=torch.channels_last)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            if use_d4_tta:
                views = get_d4_views(images)
                ef_sum: torch.Tensor | None = None
                em_sum: torch.Tensor | None = None
                lg_sum: torch.Tensor | None = None
                for v in views:
                    if channels_last:
                        v = v.contiguous(memory_format=torch.channels_last)
                    ef, em, lg = model.forward_multilayer(v)
                    ef_f = ef.float()
                    em_f = em.float()
                    ef_sum = ef_f if ef_sum is None else (ef_sum + ef_f)
                    em_sum = em_f if em_sum is None else (em_sum + em_f)
                    if lg is not None:
                        lg_f = lg.float()
                        lg_sum = lg_f if lg_sum is None else (lg_sum + lg_f)
                assert ef_sum is not None and em_sum is not None
                all_emb_final.append((ef_sum * (1.0 / 8.0)).cpu().numpy())
                all_emb_mid.append((em_sum * (1.0 / 8.0)).cpu().numpy())
                if lg_sum is not None:
                    all_logits.append((lg_sum * (1.0 / 8.0)).cpu().numpy())
            else:
                ef, em, lg = model.forward_multilayer(images)
                all_emb_final.append(ef.float().cpu().numpy())
                all_emb_mid.append(em.float().cpu().numpy())
                if lg is not None:
                    all_logits.append(lg.float().cpu().numpy())

    out: dict[str, np.ndarray] = {
        "emb_final": np.concatenate(all_emb_final, axis=0).astype(np.float32),
        "emb_mid": np.concatenate(all_emb_mid, axis=0).astype(np.float32),
    }
    if all_logits:
        out["logits"] = np.concatenate(all_logits, axis=0).astype(np.float32)
    if all_labels:
        out["labels"] = np.concatenate(all_labels, axis=0).astype(np.int64)
    if all_ids:
        out["ids"] = np.asarray(all_ids)
    return out


def _run_stage(
    model: GalaxyBackbone,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    epochs: int,
    warmup_epochs: int,
    grad_accum: int,
    num_classes: int,
    config: TrainConfig,
    spec: ModelSpec,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    scaler: torch.amp.GradScaler,
    use_viper: bool,
    use_supcon: bool,
    ema: ModelEMA | None,
    stage_tag: str,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    if epochs <= 0:
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, {}

    steps_per_epoch = max(1, math.ceil(len(train_loader) / max(1, grad_accum)))
    total_steps = steps_per_epoch * epochs
    warmup_steps = steps_per_epoch * warmup_epochs
    base_lrs = [pg["lr"] for pg in optimizer.param_groups]

    best_f1 = -1.0
    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_metrics: dict[str, float] = {}
    global_step = 0
    log_k = math.log(float(num_classes))

    criterion = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)
    supcon_crit = SupConLoss(temperature=config.supcon_temp) if (use_supcon and config.supcon_weight > 0.0) else None
    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        run_ce = 0.0
        run_sc = 0.0
        run_vp = 0.0
        n_vp = 0
        n_samples = 0

        for step_idx, (images, labels, _) in enumerate(train_loader):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if spec.channels_last:
                images = images.to(memory_format=torch.channels_last)

            do_viper = (
                use_viper
                and spec.is_vit
                and config.viper_weight > 0.0
                and random.random() < config.viper_prob
            )

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                if supcon_crit is not None and raw_model.supcon_proj is not None:
                    emb, logits = raw_model.forward_features_and_logits(images)
                    ce_loss = criterion(logits, labels)
                    z_proj = raw_model.forward_supcon_proj(emb)
                    sc_loss = supcon_crit(z_proj, labels)
                    loss = ce_loss + config.supcon_weight * sc_loss
                    sc_val = float(sc_loss.item())
                else:
                    logits = model(images)
                    ce_loss = criterion(logits, labels)
                    loss = ce_loss
                    sc_val = 0.0

                vp_val = 0.0
                if do_viper:
                    k_slice = max(2, int(round(images.size(0) * config.viper_slice_ratio)))
                    vp_logits = raw_model.forward_viper(images[:k_slice])
                    vp_loss = -F.log_softmax(vp_logits.float(), dim=-1).mean() - log_k
                    loss = loss + config.viper_weight * vp_loss
                    vp_val = float(vp_loss.item())

                loss_scaled = loss / float(grad_accum)

            if scaler.is_enabled():
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

            bs = images.size(0)
            run_ce += float(ce_loss.item()) * bs
            run_sc += sc_val * bs
            n_samples += bs
            if do_viper:
                run_vp += vp_val
                n_vp += 1

            is_update = ((step_idx + 1) % grad_accum == 0) or (step_idx + 1 == len(train_loader))
            if is_update:
                lr_mult = _cosine_lr_multiplier(global_step, total_steps, warmup_steps)
                for pg, blr in zip(optimizer.param_groups, base_lrs):
                    pg["lr"] = blr * lr_mult

                if scaler.is_enabled():
                    if config.grad_clip_norm > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    if config.grad_clip_norm > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if ema is not None:
                    ema.update(model)

        eval_model = ema.module if ema is not None else raw_model
        val_loss, val_acc, val_f1 = evaluate_closed_set(
            eval_model, val_loader, device, num_classes, use_amp, amp_dtype, spec.channels_last
        )
        dt = time.perf_counter() - t0
        sc_str = f" | sc={run_sc / max(1, n_samples):.4f}" if supcon_crit is not None else ""
        vp_str = f" | vp={run_vp / max(1, n_vp):.4f}" if n_vp > 0 else ""
        print(
            f"  [{stage_tag}] Ep {epoch:02d}/{epochs:02d} ({dt:4.1f}s) | "
            f"ce={run_ce / max(1, n_samples):.4f}{sc_str}{vp_str} | "
            f"val_loss={val_loss:.4f} | val_acc={val_acc:.4f} | val_f1={val_f1:.4f}",
            flush=True,
        )

        if val_f1 > best_f1 or (val_f1 == best_f1 and val_loss < best_loss):
            best_f1 = val_f1
            best_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in eval_model.state_dict().items()}
            best_metrics = {
                "best_val_loss": val_loss,
                "best_val_acc": val_acc,
                "best_val_f1": val_f1,
                "best_epoch": float(epoch),
            }

    assert best_state is not None
    return best_state, best_metrics


def train_and_extract_single(
    spec: ModelSpec,
    train_images: np.ndarray,
    train_idx: np.ndarray,
    train_labels: np.ndarray,
    val_idx: np.ndarray,
    val_labels: np.ndarray,
    num_classes: int,
    config: TrainConfig,
    device: torch.device,
    test_images: np.ndarray | None = None,
    test_ids: np.ndarray | None = None,
    ood_idx: np.ndarray | None = None,
    train_tta_extract: bool = True,
    tag: str = "",
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Train one backbone with LP-FT + LLRD + EMA + SupCon (+ ViPER for ViTs) and extract 8-view D4 multi-layer features."""
    t_total = time.perf_counter()
    seed_everything(config.seed)

    use_amp = bool(config.amp and device.type == "cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    bs = config.batch_size_override or spec.batch_size
    grad_accum = max(1, int(round(64 / bs))) if config.batch_size_override else spec.grad_accum
    ft_lr = config.lr_override or spec.ft_lr
    use_viper = spec.default_viper if config.use_viper is None else bool(config.use_viper)
    if not spec.is_vit:
        use_viper = False
    preprocess = config.preprocess if config.preprocess is not None else spec.default_preprocess
    asinh_alpha = config.asinh_alpha if config.asinh_alpha is not None else spec.default_asinh_alpha

    train_tf = get_train_transform(
        img_size=spec.img_size,
        mean=spec.mean,
        std=spec.std,
        preprocess=preprocess,
        asinh_alpha=asinh_alpha,
        artifact_aug_p=config.artifact_aug_p,
    )
    val_tf = get_val_transform(
        img_size=spec.img_size,
        mean=spec.mean,
        std=spec.std,
        preprocess=preprocess,
        asinh_alpha=asinh_alpha,
    )

    train_ds = CachedGalaxyDataset(train_images, train_idx, train_tf, labels=train_labels)
    train_eval_ds = CachedGalaxyDataset(train_images, train_idx, val_tf, labels=train_labels)
    val_ds = CachedGalaxyDataset(train_images, val_idx, val_tf, labels=val_labels)

    dl_common = dict(
        num_workers=config.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(config.num_workers > 0),
    )
    g = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        train_ds, batch_size=bs, shuffle=True, drop_last=True, generator=g, **dl_common
    )
    val_loader = DataLoader(val_ds, batch_size=config.eval_batch_size, shuffle=False, **dl_common)
    train_eval_loader = DataLoader(
        train_eval_ds, batch_size=config.eval_batch_size, shuffle=False, **dl_common
    )

    model = GalaxyBackbone(
        spec=spec,
        num_classes=num_classes,
        pretrained=True,
        supcon_dim=config.supcon_dim if config.supcon_weight > 0.0 else 0,
    ).to(device)
    if spec.channels_last:
        model = model.to(memory_format=torch.channels_last)

    run_model: nn.Module = model
    if config.compile_model and hasattr(torch, "compile"):
        try:
            run_model = torch.compile(model)
            print(f"[{tag or spec.name}] torch.compile enabled", flush=True)
        except Exception as exc:
            print(f"[{tag or spec.name}] torch.compile skipped ({exc})", flush=True)
            run_model = model

    prefix = tag or spec.name
    print(
        f"\n=== [{prefix}] {spec.timm_name} | img={spec.img_size} | pre={preprocess}(a={asinh_alpha}) | "
        f"bs={bs}x{grad_accum} | lr={ft_lr:.1e} | llrd={spec.llrd} | supcon={config.supcon_weight} | "
        f"viper={use_viper} | amp={amp_dtype if use_amp else 'fp32'} ===",
        flush=True,
    )

    # Stage A: Linear Probe (LP)
    if config.lp_epochs > 0:
        model.freeze_backbone()
        lp_opt = _make_adamw(model.get_head_param_groups(lr=spec.lp_lr, weight_decay=spec.weight_decay), device)
        lp_state, lp_metrics = _run_stage(
            model=run_model,  # type: ignore[arg-type]
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=lp_opt,
            epochs=config.lp_epochs,
            warmup_epochs=0,
            grad_accum=grad_accum,
            num_classes=num_classes,
            config=config,
            spec=spec,
            device=device,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            scaler=scaler,
            use_viper=False,
            use_supcon=False,
            ema=None,
            stage_tag=f"{prefix}:LP",
        )
        model.load_state_dict(lp_state)
    else:
        lp_metrics = {}

    # Stage B: Full Fine-Tune with LLRD + EMA + SupCon (+ ViPER for ViTs)
    model.unfreeze_all()
    ft_groups = model.get_llrd_param_groups(
        base_lr=ft_lr, weight_decay=spec.weight_decay, llrd=spec.llrd
    )
    ft_opt = _make_adamw(ft_groups, device)
    ema = ModelEMA(model, decay=config.ema_decay) if config.use_ema else None

    best_state, ft_metrics = _run_stage(
        model=run_model,  # type: ignore[arg-type]
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=ft_opt,
        epochs=config.ft_epochs,
        warmup_epochs=config.warmup_epochs,
        grad_accum=grad_accum,
        num_classes=num_classes,
        config=config,
        spec=spec,
        device=device,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        scaler=scaler,
        use_viper=use_viper,
        use_supcon=(config.supcon_weight > 0.0),
        ema=ema,
        stage_tag=f"{prefix}:FT",
    )
    model.load_state_dict(best_state)
    model.eval()

    # Stage 1 Multi-Layer Batched 8-View D4 Extraction (Train, Val, OOD/Test)
    t_ext = time.perf_counter()
    tr_ext = extract_multilayer_d4(
        model, train_eval_loader, device, use_d4_tta=train_tta_extract,
        use_amp=use_amp, amp_dtype=amp_dtype, channels_last=spec.channels_last,
    )
    va_ext = extract_multilayer_d4(
        model, val_loader, device, use_d4_tta=True,
        use_amp=use_amp, amp_dtype=amp_dtype, channels_last=spec.channels_last,
    )

    head_w, head_b = model.get_head_params()
    artifacts: dict[str, np.ndarray] = {
        "train_emb_final": tr_ext["emb_final"],
        "train_emb_mid": tr_ext["emb_mid"],
        "train_logits": tr_ext["logits"],
        "train_labels": tr_ext["labels"],
        "val_emb_final": va_ext["emb_final"],
        "val_emb_mid": va_ext["emb_mid"],
        "val_logits": va_ext["logits"],
        "val_labels": va_ext["labels"],
        "head_weight": head_w.numpy().astype(np.float32),
        "head_bias": head_b.numpy().astype(np.float32),
    }

    if ood_idx is not None:
        ood_ds = CachedGalaxyDataset(train_images, ood_idx, val_tf, labels=np.full(len(ood_idx), -1, dtype=np.int64))
        ood_loader = DataLoader(ood_ds, batch_size=config.eval_batch_size, shuffle=False, **dl_common)
        ood_ext = extract_multilayer_d4(
            model, ood_loader, device, use_d4_tta=True,
            use_amp=use_amp, amp_dtype=amp_dtype, channels_last=spec.channels_last,
        )
        artifacts["ood_emb_final"] = ood_ext["emb_final"]
        artifacts["ood_emb_mid"] = ood_ext["emb_mid"]
        artifacts["ood_logits"] = ood_ext["logits"]

    if test_images is not None and test_ids is not None:
        test_ds = CachedGalaxyDataset(
            test_images, np.arange(len(test_images)), val_tf, labels=None, ids=test_ids
        )
        test_loader = DataLoader(test_ds, batch_size=config.eval_batch_size, shuffle=False, **dl_common)
        te_ext = extract_multilayer_d4(
            model, test_loader, device, use_d4_tta=True,
            use_amp=use_amp, amp_dtype=amp_dtype, channels_last=spec.channels_last,
        )
        artifacts["test_emb_final"] = te_ext["emb_final"]
        artifacts["test_emb_mid"] = te_ext["emb_mid"]
        artifacts["test_logits"] = te_ext["logits"]
        artifacts["test_ids"] = te_ext["ids"]

    va_tta_preds = artifacts["val_logits"].argmax(axis=1)
    va_tta_acc = float(np.mean(va_tta_preds == artifacts["val_labels"]))
    va_tta_f1 = float(
        f1_score(
            artifacts["val_labels"], va_tta_preds,
            labels=list(range(num_classes)), average="macro", zero_division=0,
        )
    )
    dt_ext = time.perf_counter() - t_ext
    dt_all = time.perf_counter() - t_total
    print(
        f"  [{prefix}] Extracted (final={tr_ext['emb_final'].shape[1]}d, mid={tr_ext['emb_mid'].shape[1]}d, "
        f"train_d4={train_tta_extract}) in {dt_ext:.1f}s (total {dt_all:.1f}s) | "
        f"val_D4_acc={va_tta_acc:.4f} | val_D4_macro_f1={va_tta_f1:.4f}",
        flush=True,
    )

    meta = {
        "model_name": spec.name,
        "timm_name": spec.timm_name,
        "img_size": spec.img_size,
        "preprocess": preprocess,
        "asinh_alpha": asinh_alpha,
        "supcon_weight": config.supcon_weight,
        "use_viper": use_viper,
        "train_tta_extract": train_tta_extract,
        "dim_final": int(tr_ext["emb_final"].shape[1]),
        "dim_mid": int(tr_ext["emb_mid"].shape[1]),
        "num_classes": num_classes,
        "lp_metrics": lp_metrics,
        "ft_metrics": ft_metrics,
        "val_tta_acc": va_tta_acc,
        "val_tta_macro_f1": va_tta_f1,
        "elapsed_sec": dt_all,
    }
    return artifacts, meta
