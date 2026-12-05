"""v6 Training-Only Gentle Fine-Tuned ConvNeXt-Nano Teacher (15M; NEVER saved to weights/ or loaded by predict).

Strictly test-free AND strictly calibration-leakage-free:
  - Trains ONLY on tr_idx (8,000 images)
  - Early-stops ONLY on es_idx (500 images)
  - cal_idx (1,500 images) is NEVER touched during training or checkpoint selection!
  - Uses exact albumentations cv2.INTER_CUBIC 224_unit [0,1] preprocessing + gentle LLRD + L2-SP.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
import re
import time

import numpy as np
from safetensors.torch import load_file, save_file
from sklearn.metrics import f1_score
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import DEFAULT_CACHE_DIR, DEFAULT_DATA_DIR, KNOWN_CLASSES
from v5.branch_net import ModelEMA
from v5.teachers import TEACHERS, teacher_embed, teacher_path
from v6.common import (
    amp_dtype,
    cosine_mult,
    fast_train_mode,
    get_device,
    load_train_bundle_v6,
    make_v6_loaders,
    seed_everything,
    write_json,
)


class FTConvNeXtTeacher(nn.Module):
    """Training-only ConvNeXt teacher with 5-class head on global norm-pooled embedding."""

    def __init__(self, arch: str = "convnext_nano", num_classes: int = 5) -> None:
        super().__init__()
        self.backbone = timm.create_model(arch, pretrained=False, num_classes=0)
        dim = int(self.backbone.num_features)
        self.head = nn.Linear(dim, num_classes)

    def forward_all(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        o = teacher_embed(self.backbone, x)
        o["logits"] = self.head(o["emb_final"])
        return o

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_all(x)["logits"]


def load_ft_teacher(ckpt_path: Path, arch: str, device: torch.device) -> FTConvNeXtTeacher:
    m = FTConvNeXtTeacher(arch=arch, num_classes=len(KNOWN_CLASSES))
    m.load_state_dict(load_file(str(ckpt_path), device="cpu"), strict=True)
    m = m.to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def _convnext_llrd_groups(model: FTConvNeXtTeacher, base_lr: float, wd: float, llrd: float) -> list[dict]:
    max_lid = 5

    def _lid(name: str) -> int:
        if name.startswith("stem"):
            return 0
        m = re.match(r"stages\.(\d+)\.", name)
        if m:
            return int(m.group(1)) + 1
        return 4

    buckets: dict[tuple[int, float], list[nn.Parameter]] = {}
    for name, p in model.backbone.named_parameters():
        if p.requires_grad:
            w = 0.0 if (p.ndim <= 1 or name.endswith(".bias")) else wd
            buckets.setdefault((_lid(name), w), []).append(p)
    for name, p in model.head.named_parameters():
        if p.requires_grad:
            w = 0.0 if (p.ndim <= 1 or name.endswith(".bias")) else wd
            buckets.setdefault((max_lid, w), []).append(p)
    return [
        {"params": ps, "lr": base_lr * (llrd ** (max_lid - lid)), "weight_decay": w}
        for (lid, w), ps in sorted(buckets.items())
    ]


@torch.no_grad()
def _eval_loader(model: FTConvNeXtTeacher, loader, device: torch.device, dt: torch.dtype) -> tuple[float, float, float]:
    model.eval()
    lgs, ys = [], []
    for batch in loader:
        x = batch[0].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=dt, enabled=(device.type == "cuda")):
            lg = model(x).float()
        lgs.append(lg.cpu())
        ys.append(batch[1])
    lc = torch.cat(lgs, 0)
    yc = torch.cat(ys, 0)
    pred = lc.argmax(-1).numpy()
    yt = yc.numpy()
    return float(F.cross_entropy(lc, yc)), float(np.mean(pred == yt)), float(f1_score(yt, pred, average="macro"))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--teacher", default="nano", choices=["nano", "base"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lp-epochs", type=int, default=10)
    p.add_argument("--ft-epochs", type=int, default=10)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--lr", type=float, default=1.2e-4)
    p.add_argument("--llrd", type=float, default=0.80)
    p.add_argument("--l2sp", type=float, default=1e-3)
    p.add_argument("--ema", type=float, default=0.996)
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()

    dev = get_device()
    seed_everything(a.seed)
    fast_train_mode(dev)
    dt = amp_dtype(dev)
    _, _, arch, _ = TEACHERS[a.teacher]
    base_ckpt = teacher_path(a.teacher)
    if not base_ckpt.is_file():
        raise FileNotFoundError(f"Offline teacher checkpoint missing: {base_ckpt}")

    out_path = a.out or (a.cache_dir / "v6_teachers" / f"ft_convnext_{a.teacher}_s{a.seed}.safetensors")
    B = load_train_bundle_v6(a.data_dir, a.cache_dir, es_size=500, split_seed=a.seed)
    tr_loader = make_v6_loaders(B["images"], B["tr_idx"], B["y"], train=True, batch_size=a.bs, num_workers=4, drop_last=True)
    es_loader = make_v6_loaders(B["images"], B["es_idx"], B["y"], train=False, batch_size=64, num_workers=4)
    cal_loader = make_v6_loaders(B["images"], B["cal_idx"], B["y"], train=False, batch_size=64, num_workers=4)

    model = FTConvNeXtTeacher(arch=arch, num_classes=len(KNOWN_CLASSES))
    model.backbone.load_state_dict(load_file(str(base_ckpt), device="cpu"), strict=True)
    model = model.to(dev)
    init_params = {n: p.detach().clone() for n, p in model.backbone.named_parameters()}
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    # Stage A: Linear probe on frozen teacher backbone
    t0 = time.perf_counter()
    for pr in model.backbone.parameters():
        pr.requires_grad_(False)
    lp_opt = torch.optim.AdamW(model.head.parameters(), lr=3e-3, weight_decay=1e-2)
    for ep in range(a.lp_epochs):
        model.eval()
        for batch in tr_loader:
            x = batch[0].to(dev, non_blocking=True)
            yb = batch[1].to(dev, non_blocking=True)
            with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=dt, enabled=(dev.type == "cuda")):
                emb = teacher_embed(model.backbone, x)["emb_final"].float()
            loss = crit(model.head(emb), yb)
            lp_opt.zero_grad(set_to_none=True)
            loss.backward()
            lp_opt.step()
    es_l, es_a, es_f = _eval_loader(model, es_loader, dev, dt)
    print(f"[ft_teacher:{a.teacher}] LP {a.lp_epochs}ep ({time.perf_counter()-t0:.0f}s) | es_loss={es_l:.4f} acc={es_a:.4f} f1={es_f:.4f}", flush=True)

    # Stage B: Gentle LLRD + L2-SP fine-tune (early stopped STRICTLY on es_idx=500!)
    for pr in model.backbone.parameters():
        pr.requires_grad_(True)
    opt = torch.optim.AdamW(_convnext_llrd_groups(model, a.lr, 0.05, a.llrd))
    base_lrs = [g["lr"] for g in opt.param_groups]
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda" and dt == torch.float16))
    ema = ModelEMA(model, decay=a.ema)
    spe = len(tr_loader)
    total, warm, step = spe * a.ft_epochs, spe, 0
    best = (-1.0, float("inf"))
    best_sd = None
    hist = []
    for ep in range(1, a.ft_epochs + 1):
        t1 = time.perf_counter()
        model.train()
        run_ce = 0.0
        for batch in tr_loader:
            x = batch[0].to(dev, non_blocking=True)
            yb = batch[1].to(dev, non_blocking=True)
            with torch.autocast(device_type=dev.type, dtype=dt, enabled=(dev.type == "cuda")):
                lg = model(x)
                loss = crit(lg, yb)
            if a.l2sp > 0.0:
                sp = sum(((pr - init_params[n]).float().pow(2).sum()) for n, pr in model.backbone.named_parameters())
                loss = loss + (a.l2sp * 0.5 / max(1, len(init_params))) * sp
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            m = cosine_mult(step, total, warm)
            for g, b in zip(opt.param_groups, base_lrs):
                g["lr"] = b * m
            step += 1
            ema.update(model)
            run_ce += float(loss.detach())
        es_l, es_a, es_f = _eval_loader(ema.module, es_loader, dev, dt)
        hist.append({"ep": ep, "loss": run_ce / spe, "es_loss": es_l, "es_acc": es_a, "es_f1": es_f})
        print(f"[ft_teacher:{a.teacher}] FT ep {ep:02d}/{a.ft_epochs} ({time.perf_counter()-t1:.0f}s) | tr={run_ce/spe:.4f} | es_loss={es_l:.4f} acc={es_a:.4f} f1={es_f:.4f}", flush=True)
        if es_f > best[0] or (es_f == best[0] and es_l < best[1]):
            best = (es_f, es_l)
            best_sd = {k: v.detach().cpu().contiguous() for k, v in ema.module.state_dict().items()}

    assert best_sd is not None
    model.load_state_dict(best_sd)
    cal_l, cal_a, cal_f = _eval_loader(model, cal_loader, dev, dt)
    print(f"[ft_teacher:{a.teacher}] Post-hoc untouched cal(1500): loss={cal_l:.4f} acc={cal_a:.4f} f1={cal_f:.4f}", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(best_sd, str(out_path), metadata={
        "arch": arch, "teacher": a.teacher, "seed": str(a.seed),
        "es_f1": f"{best[0]:.6f}", "cal_acc_1v": f"{cal_a:.6f}",
        "usage": "TRAINING-ONLY teacher (never in weights/ or predict)",
    })
    write_json(out_path.with_suffix(".json"), {
        "teacher": a.teacher, "arch": arch, "seed": a.seed,
        "best_es_f1": best[0], "best_es_loss": best[1],
        "untouched_cal_acc_1v": cal_a, "untouched_cal_f1_1v": cal_f, "history": hist,
    })
    print(f"[ft_teacher:{a.teacher}] saved -> {out_path} in {(time.perf_counter()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
