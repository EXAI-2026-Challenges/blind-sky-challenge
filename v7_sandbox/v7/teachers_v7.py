"""v7 Training-Only Mega-Teachers (ConvNeXt-Nano 15M, ConvNeXt-Base 88M, MaxViT-Small 64M).

ALL teachers are TRAINING-ONLY (saved in base/teachers/ or scratch cache, NEVER in weights/ or predict).
Provides:
  - Offline download with exact HF commit SHA logging into base/teachers/SOURCE.txt
  - Unified forward_all(x) -> {emb_final, emb_ctr, logits} across ConvNeXt & MaxViT
  - Leak-free gentle LLRD + L2-SP fine-tuning (tr=8,000, es=500, cal=1,500 untouched!)
  - MultiFTTeacherSet & MultiFrozenTeacherSet for 3-teacher CNN + Hybrid-ViT distillation
"""
from __future__ import annotations

import argparse
from datetime import date
import os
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

from config import DEFAULT_CACHE_DIR, KNOWN_CLASSES
from ood_scoring import fit_temperature
from v5.branch_net import ModelEMA
from v7.common_v7 import (
    GpuImageBank224,
    amp_dtype,
    cosine_mult,
    deterministic_fp32,
    fast_train_mode,
    get_device,
    load_test_bundle_v7,
    load_train_bundle_v7,
    make_train_loader_v7,
    seed_everything,
    seq_batches,
    write_json,
)
from data import get_d4_views

TEACHER_DIR = Path(os.environ.get("BLINDSKY_TEACHER_DIR", "base/teachers"))

# name -> (HF repo, pinned sha or None to resolve, timm arch, filename, emb_dim)
TEACHER_SPECS: dict[str, tuple[str, str | None, str, str, int]] = {
    "nano": (
        "mwalmsley/zoobot-encoder-convnext_nano",
        "494bae25811233bb6cec2389322b09866bfdbe08",
        "convnext_nano",
        "zoobot_convnext_nano.safetensors",
        640,
    ),
    "base": (
        "mwalmsley/zoobot-encoder-convnext_base",
        "83443aa79fbec1618360e422f66994ec5b809508",
        "convnext_base",
        "zoobot_convnext_base.safetensors",
        1024,
    ),
    "maxvit": (
        "mwalmsley/zoobot-encoder-maxvit_rmlp_small_rw_224",
        None,
        "maxvit_rmlp_small_rw_224",
        "zoobot_maxvit_small.safetensors",
        768,
    ),
}


def teacher_ckpt_path(name: str) -> Path:
    return TEACHER_DIR / TEACHER_SPECS[name][3]


def download_base_zoobot_e0(base_dir: Path = Path("base")) -> Path:
    out = base_dir / "zoobot_efficientnet_b0.safetensors"
    if out.is_file():
        return out
    from huggingface_hub import hf_hub_download

    repo = "mwalmsley/zoobot-encoder-efficientnet_b0"
    sha = "48c010653c7670155ad8685d06d2dea0088a4a02"
    p = hf_hub_download(repo_id=repo, filename="pytorch_model.bin", revision=sha)
    sd = torch.load(p, map_location="cpu", weights_only=True)
    sd = {k.replace("encoder.", "", 1) if k.startswith("encoder.") else k: v.contiguous().clone() for k, v in sd.items()}
    m = timm.create_model("efficientnet_b0", pretrained=False, num_classes=0)
    res = m.load_state_dict(sd, strict=False)
    assert not res.missing_keys, f"zoobot_e0 missing keys: {res.missing_keys[:5]}"
    clean_sd = {k: v.contiguous().clone() for k, v in m.state_dict().items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(clean_sd, str(out), metadata={"repo": repo, "sha": sha, "arch": "efficientnet_b0"})
    src = base_dir / "SOURCE.txt"
    if not src.is_file():
        n_el = sum(v.numel() for v in clean_sd.values())
        n_pr = sum(p_.numel() for p_ in m.parameters())
        src.write_text(
            f"Repo ID: {repo}\nURL: https://huggingface.co/{repo}\nCommit SHA: {sha}\n"
            f"Download Date: {date.today().isoformat()}\nBackbone Params: {n_pr}\n"
            f"Total State Dict Elements (incl BN buffers): {n_el}\n",
            encoding="utf-8",
        )
    return out


def download_teacher_v7(name: str) -> Path:
    out = teacher_ckpt_path(name)
    if out.is_file():
        return out
    from huggingface_hub import HfApi, hf_hub_download

    repo, sha, arch, _, _ = TEACHER_SPECS[name]
    if sha is None:
        sha = HfApi().model_info(repo).sha
    # Try model.safetensors then pytorch_model.bin
    sd = None
    for fname in ("model.safetensors", "pytorch_model.bin"):
        try:
            p = hf_hub_download(repo_id=repo, filename=fname, revision=sha)
            sd = load_file(p, device="cpu") if fname.endswith(".safetensors") else torch.load(p, map_location="cpu", weights_only=True)
            break
        except Exception:
            continue
    assert sd is not None, f"Could not download weights for {repo}"
    sd = {k.replace("encoder.", "", 1) if k.startswith("encoder.") else k: v.contiguous().clone() for k, v in sd.items()}
    m = timm.create_model(arch, pretrained=False, num_classes=0)
    res = m.load_state_dict(sd, strict=False)
    assert not res.missing_keys, f"teacher {name} missing keys: {res.missing_keys[:8]}"
    clean_sd = {k: v.contiguous().clone() for k, v in m.state_dict().items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(clean_sd, str(out), metadata={"repo": repo, "sha": str(sha), "arch": arch})
    n_el = sum(v.numel() for v in clean_sd.values())
    src = TEACHER_DIR / "SOURCE.txt"
    existing = src.read_text(encoding="utf-8") if src.is_file() else ""
    if repo not in existing:
        with open(src, "a", encoding="utf-8") as f:
            f.write(
                f"Repo ID: {repo}\nURL: https://huggingface.co/{repo}\nCommit SHA: {sha}\n"
                f"Download Date: {date.today().isoformat()}\nArch: timm {arch}\nElements: {n_el}\n"
                f"Usage: TRAINING-ONLY frozen/FT teacher (never in weights/, never loaded by predict)\n\n"
            )
    return out


def embed_backbone(backbone: nn.Module, x01_224: torch.Tensor) -> dict[str, torch.Tensor]:
    """Unified global + 3x3-center embedding across ConvNeXt and MaxViT."""
    fm = backbone.forward_features(x01_224)  # (B, C, 7, 7)
    h, w = fm.shape[-2:]
    ch, cw = h // 2, w // 2
    ctr_fm = fm[:, :, ch - 1:ch + 2, cw - 1:cw + 2]
    emb_f = backbone.forward_head(fm, pre_logits=True)
    emb_c = backbone.forward_head(ctr_fm, pre_logits=True)
    return {"emb_final": emb_f, "emb_ctr": emb_c}


class FTTeacherV7(nn.Module):
    def __init__(self, arch: str, num_classes: int = 5) -> None:
        super().__init__()
        self.backbone = timm.create_model(arch, pretrained=False, num_classes=0)
        self.head = nn.Linear(int(self.backbone.num_features), num_classes)

    def forward_all(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        o = embed_backbone(self.backbone, x)
        o["logits"] = self.head(o["emb_final"])
        return o

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_all(x)["logits"]


def load_frozen_teacher_v7(name: str, device: torch.device) -> nn.Module:
    _, _, arch, _, _ = TEACHER_SPECS[name]
    m = timm.create_model(arch, pretrained=False, num_classes=0)
    m.load_state_dict(load_file(str(teacher_ckpt_path(name)), device="cpu"), strict=True)
    m = m.to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def load_ft_teacher_v7(ckpt_path: Path, name: str, device: torch.device) -> FTTeacherV7:
    _, _, arch, _, _ = TEACHER_SPECS[name]
    m = FTTeacherV7(arch=arch, num_classes=len(KNOWN_CLASSES))
    m.load_state_dict(load_file(str(ckpt_path), device="cpu"), strict=True)
    m = m.to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


class MultiFrozenTeacherSet:
    """One or more frozen mega-teachers -> concatenated per-teacher standardized embeddings."""

    def __init__(self, names: list[str], device: torch.device) -> None:
        self.names = list(names)
        self.models = [load_frozen_teacher_v7(n, device) for n in self.names]
        self.dim = sum(TEACHER_SPECS[n][4] for n in self.names)
        self.device = device
        self.stats: list[tuple[torch.Tensor, torch.Tensor]] = []

    @torch.no_grad()
    def _raw(self, x: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        ef, ec = [], []
        dt = amp_dtype(self.device)
        for m in self.models:
            with torch.autocast(device_type=self.device.type, dtype=dt, enabled=(self.device.type == "cuda")):
                o = embed_backbone(m, x)
            ef.append(o["emb_final"].float())
            ec.append(o["emb_ctr"].float())
        return ef, ec

    @torch.no_grad()
    def fit_stats(self, bank: GpuImageBank224, idx: np.ndarray, bs: int = 64) -> None:
        accs: list[list[torch.Tensor]] = [[] for _ in self.models]
        for bi in seq_batches(idx, bs):
            ef, _ = self._raw(bank.batch01(bi))
            for i, t in enumerate(ef):
                accs[i].append(t.cpu())
        self.stats = []
        for a in accs:
            z = torch.cat(a, 0)
            self.stats.append((z.mean(0).to(self.device), z.std(0).clamp_min(1e-4).to(self.device)))

    @torch.no_grad()
    def target(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        ef, ec = self._raw(x)
        return {
            "emb_final": torch.cat([(t - mu) / sd for t, (mu, sd) in zip(ef, self.stats)], dim=1),
            "emb_ctr": torch.cat([(t - mu) / sd for t, (mu, sd) in zip(ec, self.stats)], dim=1),
        }


class MultiFTTeacherSet:
    """One or more fine-tuned mega-teachers -> ensembled teacher probs + concatenated standardized embeddings."""

    def __init__(self, names: list[str], ckpts: list[Path], device: torch.device) -> None:
        self.names = list(names)
        self.models = [load_ft_teacher_v7(p, n, device) for n, p in zip(names, ckpts)]
        self.dim = sum(TEACHER_SPECS[n][4] for n in self.names)
        self.device = device
        self.stats: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.temps: list[float] = [1.0 for _ in self.names]

    @torch.no_grad()
    def _raw(self, x: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
        ef, ec, lg = [], [], []
        dt = amp_dtype(self.device)
        for m in self.models:
            with torch.autocast(device_type=self.device.type, dtype=dt, enabled=(self.device.type == "cuda")):
                o = m.forward_all(x)
            ef.append(o["emb_final"].float())
            ec.append(o["emb_ctr"].float())
            lg.append(o["logits"].float())
        return ef, ec, lg

    @torch.no_grad()
    def fit_stats(self, bank: GpuImageBank224, tr_idx: np.ndarray, es_idx: np.ndarray, y: np.ndarray, bs: int = 64) -> None:
        accs: list[list[torch.Tensor]] = [[] for _ in self.models]
        for bi in seq_batches(tr_idx, bs):
            ef, _, _ = self._raw(bank.batch01(bi))
            for i, t in enumerate(ef):
                accs[i].append(t.cpu())
        self.stats = []
        for a in accs:
            z = torch.cat(a, 0)
            self.stats.append((z.mean(0).to(self.device), z.std(0).clamp_min(1e-4).to(self.device)))
        # Fit teacher temperature strictly on es_idx (NEVER cal_idx!)
        es_lgs: list[list[torch.Tensor]] = [[] for _ in self.models]
        for bi in seq_batches(es_idx, bs):
            _, _, lg = self._raw(bank.batch01(bi))
            for i, t in enumerate(lg):
                es_lgs[i].append(t.cpu())
        self.temps = [float(fit_temperature(torch.cat(a, 0).numpy(), y[es_idx])) for a in es_lgs]

    @torch.no_grad()
    def target(self, x: torch.Tensor, t_kd: float = 2.0) -> dict[str, torch.Tensor]:
        ef, ec, lg = self._raw(x)
        # Ensemble temperature-scaled soft probabilities (calibrated across architectures)
        probs = torch.stack([F.softmax(l / (T * t_kd), dim=1) for l, T in zip(lg, self.temps)], dim=0).mean(0)
        return {
            "emb_final": torch.cat([(t - mu) / sd for t, (mu, sd) in zip(ef, self.stats)], dim=1),
            "emb_ctr": torch.cat([(t - mu) / sd for t, (mu, sd) in zip(ec, self.stats)], dim=1),
            "soft_probs": probs,
        }


def _llrd_groups(model: FTTeacherV7, base_lr: float, wd: float, llrd: float) -> list[dict]:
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
def _eval_bank(model: FTTeacherV7, bank: GpuImageBank224, idx: np.ndarray, y: np.ndarray, device: torch.device, bs: int = 64) -> tuple[float, float, float]:
    model.eval()
    dt = amp_dtype(device)
    lgs = []
    for bi in seq_batches(idx, bs):
        x = bank.batch01(bi)
        with torch.autocast(device_type=device.type, dtype=dt, enabled=(device.type == "cuda")):
            lgs.append(model(x).float().cpu())
    lc = torch.cat(lgs, 0)
    yt = y[idx]
    pred = lc.argmax(-1).numpy()
    return float(F.cross_entropy(lc, torch.as_tensor(yt))), float(np.mean(pred == yt)), float(f1_score(yt, pred, average="macro"))


@torch.inference_mode()
def extract_teacher_oracle(
    model: FTTeacherV7, images_224: np.ndarray, idx: np.ndarray, device: torch.device, n_views: int = 4, bs: int = 64
) -> dict[str, np.ndarray]:
    """Fast diagnostic oracle extraction (fp16 autocast, n_views D4) for Gate 4 flip auditing."""
    model.eval()
    bank = GpuImageBank224(images_224, device)
    dt = amp_dtype(device)
    acc: dict[str, list[np.ndarray]] = {"emb_final": [], "emb_ctr": [], "logits": []}
    for bi in seq_batches(idx, bs):
        x = bank.batch01(bi)
        views = get_d4_views(x)[:n_views]
        sums: dict[str, torch.Tensor] | None = None
        for v in views:
            with torch.autocast(device_type=device.type, dtype=dt, enabled=(device.type == "cuda")):
                o = model.forward_all(v)
            if sums is None:
                sums = {k: o[k].float().clone() for k in acc}
            else:
                for k in acc:
                    sums[k] += o[k].float()
        assert sums is not None
        for k in acc:
            acc[k].append((sums[k] / float(len(views))).cpu().numpy())
    del bank
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {k: np.concatenate(v, 0).astype(np.float32) for k, v in acc.items()}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--teacher", required=True, choices=list(TEACHER_SPECS.keys()))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lp-epochs", type=int, default=6)
    p.add_argument("--ft-epochs", type=int, default=8)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=1.0e-4)
    p.add_argument("--llrd", type=float, default=0.80)
    p.add_argument("--l2sp", type=float, default=1e-3)
    p.add_argument("--ema", type=float, default=0.996)
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--oracle-views", type=int, default=4, help=">0 caches diagnostic oracle features for Gate 4")
    p.add_argument("--data-dir", default="auto")
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--scratch-dir", type=Path, default=Path("cache/v7_teachers"))
    a = p.parse_args()

    dev = get_device()
    seed_everything(a.seed)
    fast_train_mode(dev)
    dt = amp_dtype(dev)
    _, _, arch, _, _ = TEACHER_SPECS[a.teacher]
    base_ckpt = teacher_ckpt_path(a.teacher)
    if not base_ckpt.is_file():
        raise FileNotFoundError(f"Offline teacher checkpoint missing: {base_ckpt}. Run v7.prepare_v7 first.")

    out_ckpt = a.scratch_dir / f"ft_{a.teacher}_s{a.seed}.safetensors"
    B = load_train_bundle_v7(a.data_dir, a.cache_dir, es_size=500, split_seed=a.seed)
    tr_loader = make_train_loader_v7(B["images"], B["tr_idx"], B["y"], batch_size=a.bs, num_workers=2, drop_last=True)
    bank_tr = GpuImageBank224(B["images_224"], dev)

    model = FTTeacherV7(arch=arch, num_classes=len(KNOWN_CLASSES))
    model.backbone.load_state_dict(load_file(str(base_ckpt), device="cpu"), strict=True)
    if a.grad_ckpt and hasattr(model.backbone, "set_grad_checkpointing"):
        model.backbone.set_grad_checkpointing(True)
    model = model.to(dev)
    init_params = {n: pr.detach().clone() for n, pr in model.backbone.named_parameters()}
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    t0 = time.perf_counter()
    for pr in model.backbone.parameters():
        pr.requires_grad_(False)
    lp_opt = torch.optim.AdamW(model.head.parameters(), lr=3e-3, weight_decay=1e-2)
    for _ in range(a.lp_epochs):
        model.eval()
        for batch in tr_loader:
            x = batch[0].to(dev, non_blocking=True)
            yb = batch[1].to(dev, non_blocking=True)
            with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=dt, enabled=(dev.type == "cuda")):
                emb = embed_backbone(model.backbone, x)["emb_final"].float()
            loss = crit(model.head(emb), yb)
            lp_opt.zero_grad(set_to_none=True)
            loss.backward()
            lp_opt.step()
    es_l, es_a, es_f = _eval_bank(model, bank_tr, B["es_idx"], B["y"], dev)
    print(f"[v7_teacher:{a.teacher}] LP {a.lp_epochs}ep ({time.perf_counter()-t0:.0f}s) | es_loss={es_l:.4f} acc={es_a:.4f}", flush=True)

    for pr in model.backbone.parameters():
        pr.requires_grad_(True)
    opt = torch.optim.AdamW(_llrd_groups(model, a.lr, 0.05, a.llrd))
    base_lrs = [g["lr"] for g in opt.param_groups]
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda" and dt == torch.float16))
    ema = ModelEMA(model, decay=a.ema)
    opt_steps_per_ep = max(1, len(tr_loader) // max(1, a.grad_accum))
    total, warm, step = opt_steps_per_ep * a.ft_epochs, opt_steps_per_ep, 0
    best, best_sd, hist = (-1.0, float("inf")), None, []
    for ep in range(1, a.ft_epochs + 1):
        t1 = time.perf_counter()
        model.train()
        opt.zero_grad(set_to_none=True)
        run_ce = 0.0
        for bi_i, batch in enumerate(tr_loader):
            x = batch[0].to(dev, non_blocking=True)
            yb = batch[1].to(dev, non_blocking=True)
            with torch.autocast(device_type=dev.type, dtype=dt, enabled=(dev.type == "cuda")):
                loss = crit(model(x), yb)
            if a.l2sp > 0.0:
                sp = sum(((pr - init_params[n]).float().pow(2).sum()) for n, pr in model.backbone.named_parameters())
                loss = loss + (a.l2sp * 0.5 / max(1, len(init_params))) * sp
            run_ce += float(loss.detach())
            scaler.scale(loss / float(a.grad_accum)).backward()
            if (bi_i + 1) % a.grad_accum == 0 or (bi_i + 1) == len(tr_loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                m = cosine_mult(step, total, warm)
                for g, b in zip(opt.param_groups, base_lrs):
                    g["lr"] = b * m
                step += 1
                ema.update(model)
        es_l, es_a, es_f = _eval_bank(ema.module, bank_tr, B["es_idx"], B["y"], dev)
        hist.append({"ep": ep, "tr": run_ce / len(tr_loader), "es_loss": es_l, "es_acc": es_a, "es_f1": es_f})
        print(f"[v7_teacher:{a.teacher}] FT ep {ep:02d}/{a.ft_epochs} ({time.perf_counter()-t1:.0f}s) | tr={run_ce/len(tr_loader):.4f} | es_loss={es_l:.4f} acc={es_a:.4f}", flush=True)
        if es_f > best[0] or (es_f == best[0] and es_l < best[1]):
            best = (es_f, es_l)
            best_sd = {k: v.detach().cpu().contiguous() for k, v in ema.module.state_dict().items()}

    assert best_sd is not None
    model.load_state_dict(best_sd)
    cal_l, cal_a, cal_f = _eval_bank(model, bank_tr, B["cal_idx"], B["y"], dev)
    print(f"[v7_teacher:{a.teacher}] Post-hoc untouched cal(1500): loss={cal_l:.4f} acc={cal_a:.4f} f1={cal_f:.4f}", flush=True)
    del bank_tr, ema, init_params
    torch.cuda.empty_cache()

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    save_file(best_sd, str(out_ckpt), metadata={"arch": arch, "teacher": a.teacher, "seed": str(a.seed), "cal_acc_1v": f"{cal_a:.6f}"})
    write_json(out_ckpt.with_suffix(".json"), {
        "teacher": a.teacher, "arch": arch, "seed": a.seed,
        "best_es_f1": best[0], "untouched_cal_acc_1v": cal_a, "history": hist,
    })

    if a.oracle_views > 0:
        T = load_test_bundle_v7(a.data_dir, a.cache_dir)
        or_tr = extract_teacher_oracle(model, B["images_224"], B["tr_pool"], dev, n_views=a.oracle_views, bs=64)
        or_ca = extract_teacher_oracle(model, B["images_224"], B["cal_idx"], dev, n_views=a.oracle_views, bs=64)
        or_te = extract_teacher_oracle(model, T["images_224"], np.arange(len(T["ids"])), dev, n_views=a.oracle_views, bs=64)
        or_path = a.scratch_dir / f"oracle_ft_{a.teacher}_s{a.seed}.npz"
        np.savez(
            or_path,
            tr_f=or_tr["emb_final"], tr_c=or_tr["emb_ctr"], tr_y=B["y"][B["tr_pool"]],
            va_f=or_ca["emb_final"], va_c=or_ca["emb_ctr"], va_lg=or_ca["logits"], va_y=B["y"][B["cal_idx"]],
            te_f=or_te["emb_final"], te_c=or_te["emb_ctr"], te_lg=or_te["logits"],
        )
        print(f"[v7_teacher:{a.teacher}] cached diagnostic oracle -> {or_path} (cal_acc_d4={np.mean(or_ca['logits'].argmax(-1)==B['y'][B['cal_idx']]):.4f})", flush=True)
    print(f"[v7_teacher:{a.teacher}] done in {(time.perf_counter()-t0)/60:.1f} min -> {out_ckpt}", flush=True)


if __name__ == "__main__":
    main()
