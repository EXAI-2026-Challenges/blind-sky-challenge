"""v5 STRICTLY TEST-FREE trainer (never touches test.csv / test images).

Subcommands
  ft   : champion recipe from scratch (15-ep LP + 10-ep gentle LLRD Clean-CE FT, EMA, inductive BN refresh), GPU-aug.
         Optional --anchor-teacher: frozen-foundation feature anchoring during FT (training-only projector, 0 inference cost).
  dpa  : (final, teacher-free) Dual-Pass Adapter: frozen pretrained base = view "frz"; adapter "task" (own BN + head) = T.
  ssv  : (final, teacher-free) VICReg second view "ssv" on a frozen `ft` run, no labels, no teacher.
  fdv  : (BANNED in the final submission: needs a >5M teacher) Foundation-Distilled second View. Loads an `ft` run as the frozen base pass T (bit-identical champion), adds
         adapter branch "fdv" (LoRA all 1x1 + depthwise/stem deltas + own BN) trained with ZERO class labels to mimic a
         frozen Zoobot ConvNeXt teacher (relational CL2N Gram + projector cosine) on augmented + label-free-mixup train images.

Every run exports weights/<run>/model.safetensors (<= 5,000,000 elems, hard-asserted) + weights/<run>/train_bank.safetensors
and outputs/<run>/{feats_trva.npz, train_summary.json}.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
from safetensors.torch import load_file, save_file
from sklearn.metrics import f1_score
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import DEFAULT_CACHE_DIR, DEFAULT_DATA_DIR, DEFAULT_OUTPUTS_DIR, DEFAULT_WEIGHTS_DIR, MAX_INFERENCE_PARAMS
from models import ZoobotMultiStageNet
from ood_scoring import run_ood_sign_assertions
from v5.branch_net import ModelEMA, MultiBranchZoobot, TensorEMA, llrd_param_groups
from v5.common import (
    amp_dtype,
    cosine_mult,
    fast_train_mode,
    get_device,
    load_train_bundle,
    save_feats,
    seed_everything,
    write_json,
)
from v5.extract import extract_multibranch
from v5.gpu_data import GpuImageBank, epoch_batches, eval_prep, mixup_unlabeled, paired_mix, seq_batches, train_aug
from v5.ood_v5 import fit_v5, save_bank

CL = torch.channels_last


# ---------------------------------------------------------------------------
# Teachers & distillation losses
# ---------------------------------------------------------------------------

class TeacherSet:
    """One or more frozen teachers -> concatenated per-teacher-standardised embeddings (global + centre)."""

    def __init__(self, names: list[str], device: torch.device) -> None:
        from v5.teachers import TEACHERS, load_teacher  # lazy: the teacher-free final path never imports teacher code
        self.names = names
        self.models = [load_teacher(n, device) for n in names]
        self.dim = sum(TEACHERS[n][3] for n in names)
        self.stats: list[tuple[torch.Tensor, torch.Tensor]] = []

    @torch.no_grad()
    def raw(self, x01_224: torch.Tensor) -> dict[str, list[torch.Tensor]]:
        out: dict[str, list[torch.Tensor]] = {"emb_final": [], "emb_ctr": []}
        for m in self.models:
            with torch.autocast(device_type=x01_224.device.type, dtype=torch.float16, enabled=x01_224.is_cuda):
                from v5.teachers import teacher_embed
                o = teacher_embed(m, x01_224)
            out["emb_final"].append(o["emb_final"].float())
            out["emb_ctr"].append(o["emb_ctr"].float())
        return out

    @torch.no_grad()
    def fit_stats(self, bank: GpuImageBank, idx: np.ndarray, bs: int = 128) -> None:
        accs: list[list[torch.Tensor]] = [[] for _ in self.models]
        for bi in seq_batches(idx, bs):
            r = self.raw(eval_prep(bank.batch01(bi)))["emb_final"]
            for i, t in enumerate(r):
                accs[i].append(t)
        for a in accs:
            z = torch.cat(a, 0)
            self.stats.append((z.mean(0), z.std(0).clamp_min(1e-4)))

    @torch.no_grad()
    def target(self, x01_224: torch.Tensor) -> dict[str, torch.Tensor]:
        r = self.raw(x01_224)
        return {k: torch.cat([(t - mu) / sd for t, (mu, sd) in zip(v, self.stats)], dim=1) for k, v in r.items()}


def _cl2n(z: torch.Tensor) -> torch.Tensor:
    return F.normalize(z - z.mean(0, keepdim=True), dim=1)


def relational_loss(s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """MSE between in-batch CL2N cosine Gram matrices (projector-free: shapes the student's OWN geometry)."""
    gs, gt = _cl2n(s.float()), _cl2n(t.float())
    return ((gs @ gs.T - gt @ gt.T) ** 2).mean()


def distill_loss(s_f: torch.Tensor, s_c: torch.Tensor, tgt: dict[str, torch.Tensor], proj: nn.Module,
                 w_rel: float, w_cos: float) -> tuple[torch.Tensor, dict[str, float]]:
    l_rel = relational_loss(s_f, tgt["emb_final"]) + 0.5 * relational_loss(s_c, tgt["emb_ctr"])
    l_cos = 1.0 - F.cosine_similarity(proj(s_f.float()), tgt["emb_final"], dim=1).mean()
    return w_rel * l_rel + w_cos * l_cos, {"rel": float(l_rel.detach()), "cos": float(l_cos.detach())}


# ---------------------------------------------------------------------------
# Shared post-training: inductive BN refresh, export, bank
# ---------------------------------------------------------------------------

@torch.no_grad()
def inductive_bn_refresh(fwd, bn_modules: list[nn.Module], bank: GpuImageBank, idx: np.ndarray, bs: int = 128) -> None:
    """Recompute BN running stats as the exact cumulative average over CLEAN real ID train images only."""
    saved = []
    for m in bn_modules:
        m.reset_running_stats()
        saved.append((m, m.momentum, m.training))
        m.momentum = None
        m.train()
    for bi in seq_batches(idx, bs):
        fwd(eval_prep(bank.batch01(bi)))
    for m, mom, tr in saved:
        m.momentum = mom
        m.train(tr)


def finalize_run(args: argparse.Namespace, net: MultiBranchZoobot, bank: GpuImageBank, B: dict,
                 views: list[str], active_fusion: str, summary: dict) -> None:
    net = net.to(memory_format=torch.contiguous_format).eval()
    run_w = args.weights_dir / args.run
    run_o = args.outputs_dir / args.run
    sd, meta = net.export()
    n_el = int(meta["elements"])
    run_w.mkdir(parents=True, exist_ok=True)
    save_file(sd, str(run_w / "model.safetensors"), metadata=meta)

    t0 = time.perf_counter()
    assert list(views) == net.views, (views, net.views)
    tr = extract_multibranch(net, bank, B["tr_idx"], net.roles)
    va = extract_multibranch(net, bank, B["va_idx"], net.roles)
    y_tr, y_va = B["y"][B["tr_idx"]], B["y"][B["va_idx"]]
    va_acc = float(np.mean(va["T"]["logits"].argmax(-1) == y_va))
    va_f1 = float(f1_score(y_va, va["T"]["logits"].argmax(-1), average="macro"))
    print(f"[{args.run}] fp32 8xD4 extraction {time.perf_counter()-t0:.0f}s | T val_acc(8xD4)={va_acc:.4f} f1={va_f1:.4f}", flush=True)

    tr_a, va_a = B["astro"][B["tr_idx"]], B["astro"][B["va_idx"]]
    scorer, va_blocks = fit_v5(tr, va, tr_a, va_a, y_tr, y_va, views)
    taus = save_bank(run_w / "train_bank.safetensors", scorer, tr, tr_a, y_tr, va_blocks, va["T"]["logits"], y_va,
                     model_filename="model.safetensors", run_name=args.run, active_fusion=active_fusion)
    save_feats(run_o / "feats_trva.npz", {f"tr_{v}": d for v, d in tr.items()} | {f"va_{v}": d for v, d in va.items()},
               y_tr=y_tr, y_va=y_va, tr_astro=tr_a, va_astro=va_a)
    summary.update({"run": args.run, "elements": n_el, "headroom": MAX_INFERENCE_PARAMS - n_el, "views": views,
                    "active_fusion": active_fusion, "val_acc_8xd4": va_acc, "val_f1_8xd4": va_f1, "taus_q92": taus})
    write_json(run_o / "train_summary.json", summary)
    print(f"[{args.run}] exported {n_el:,}/{MAX_INFERENCE_PARAMS:,} elems (PASS) + bank (views={views})", flush=True)


# ---------------------------------------------------------------------------
# ft: champion recipe (+ optional foundation anchoring)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _eval_closed(model: ZoobotMultiStageNet, bank: GpuImageBank, idx: np.ndarray, y: np.ndarray, dt: torch.dtype) -> tuple[float, float, float]:
    model.eval()
    lgs = []
    for bi in seq_batches(idx, 128):
        x = eval_prep(bank.batch01(bi)).contiguous(memory_format=CL)
        with torch.autocast(device_type=x.device.type, dtype=dt, enabled=x.is_cuda):
            lgs.append(model.head(model.backbone(x)).float())
    lg = torch.cat(lgs).cpu()
    yt = torch.as_tensor(y)
    pred = lg.argmax(-1).numpy()
    return float(F.cross_entropy(lg, yt)), float(np.mean(pred == y)), float(f1_score(y, pred, average="macro"))


def _linear_probe(model: ZoobotMultiStageNet, bank: GpuImageBank, tr_idx: np.ndarray, y_dev: torch.Tensor,
                  rng: np.random.Generator, epochs: int, bs: int, crit: nn.Module, dev: torch.device, dt: torch.dtype) -> None:
    """Stage A (shared by ft and dpa): head-only AdamW lr 3e-3 on the frozen backbone (BN eval), with augmentation."""
    for p in model.backbone.parameters():
        p.requires_grad_(False)
    lp_opt = torch.optim.AdamW(model.head.parameters(), lr=3e-3, weight_decay=1e-2)
    for _ in range(epochs):
        model.eval()
        for bi in epoch_batches(tr_idx, bs, rng):
            x = train_aug(bank.batch01(bi)).contiguous(memory_format=CL)
            with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=dt, enabled=dev.type == "cuda"):
                emb = model.backbone(x)
            loss = crit(model.head(emb.float()), y_dev[torch.as_tensor(bi, device=dev)])
            lp_opt.zero_grad(set_to_none=True)
            loss.backward()
            lp_opt.step()


def run_ft(args: argparse.Namespace) -> None:
    dev = get_device()
    seed_everything(args.seed)
    fast_train_mode(dev)
    dt = amp_dtype(dev)
    B = load_train_bundle(args.data_dir, args.cache_dir)
    bank = GpuImageBank(B["images"], dev)
    tr_idx, va_idx, y = B["tr_idx"], B["va_idx"], B["y"]
    rng = np.random.default_rng(args.seed)
    y_dev = torch.from_numpy(np.ascontiguousarray(y)).to(dev)

    model = ZoobotMultiStageNet(num_classes=5, pretrained=True).to(dev).to(memory_format=CL)
    crit = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    teachers = None
    proj = None
    if args.anchor_teacher != "none" and args.anchor_w > 0:
        teachers = TeacherSet(args.anchor_teacher.split(","), dev)
        teachers.fit_stats(bank, tr_idx)
        proj = nn.Linear(model.num_features, teachers.dim).to(dev)

    # Stage A: linear probe on the frozen backbone (BN eval), with aug
    t0 = time.perf_counter()
    _linear_probe(model, bank, tr_idx, y_dev, rng, args.lp_epochs, args.bs, crit, dev, dt)
    vl, va, vf = _eval_closed(model, bank, va_idx, y[va_idx], dt)
    print(f"[{args.run}] LP {args.lp_epochs} ep ({time.perf_counter()-t0:.0f}s) | val_loss={vl:.4f} acc={va:.4f} f1={vf:.4f}", flush=True)

    # Stage B: gentle LLRD Clean-CE fine-tune (+ optional anchoring)
    for p in model.backbone.parameters():
        p.requires_grad_(True)
    groups = llrd_param_groups(model, args.lr, args.wd, args.llrd)
    if proj is not None:
        groups.append({"params": list(proj.parameters()), "lr": 1e-3, "weight_decay": 1e-4})
    opt = torch.optim.AdamW(groups)
    base_lrs = [g["lr"] for g in opt.param_groups]
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda" and dt == torch.float16))
    ema = ModelEMA(model, decay=args.ema)
    spe = len(tr_idx) // args.bs
    total, warm, step = spe * args.ft_epochs, spe * args.warmup_epochs, 0
    best = (-1.0, float("inf"))
    best_sd = None
    hist = []
    for ep in range(1, args.ft_epochs + 1):
        t0 = time.perf_counter()
        model.train()
        run_ce = run_an = 0.0
        for bi in epoch_batches(tr_idx, args.bs, rng):
            x = train_aug(bank.batch01(bi))
            tgt = teachers.target(x) if teachers is not None else None
            x = x.contiguous(memory_format=CL)
            with torch.autocast(device_type=dev.type, dtype=dt, enabled=dev.type == "cuda"):
                fm = model.backbone.forward_features(x)
                emb = fm.mean(dim=(-2, -1))
                loss = crit(model.head(emb), y_dev[torch.as_tensor(bi, device=dev)])
            run_ce += float(loss.detach())
            if tgt is not None:
                ctr = fm[:, :, 2:5, 2:5].mean(dim=(-2, -1))
                l_an, _ = distill_loss(emb, ctr, tgt, proj, args.w_rel, args.w_cos)
                loss = loss + args.anchor_w * l_an
                run_an += float(l_an.detach())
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
        vl, va, vf = _eval_closed(ema.module, bank, va_idx, y[va_idx], dt)
        hist.append({"ep": ep, "ce": run_ce / spe, "anchor": run_an / spe, "val_loss": vl, "val_acc": va, "val_f1": vf})
        print(f"[{args.run}] FT ep {ep:02d}/{args.ft_epochs} ({time.perf_counter()-t0:.0f}s) | ce={run_ce/spe:.4f} "
              f"anchor={run_an/spe:.4f} | val_loss={vl:.4f} acc={va:.4f} f1={vf:.4f}", flush=True)
        if vf > best[0] or (vf == best[0] and vl < best[1]):
            best = (vf, vl)
            best_sd = {k: v.detach().clone() for k, v in ema.module.state_dict().items()}
    assert best_sd is not None
    model.load_state_dict(best_sd)
    del ema, teachers
    bn_mods = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    model.eval()
    inductive_bn_refresh(lambda x: model.backbone(x.contiguous(memory_format=CL)), bn_mods, bank, tr_idx)
    model.eval()

    net = MultiBranchZoobot(model)
    finalize_run(args, net, bank, B, views=[], active_fusion="S_v4",
                 summary={"mode": "ft", "args": vars(args) | {"data_dir": str(args.data_dir)}, "best_val_f1": best[0], "history": hist})


# ---------------------------------------------------------------------------
# dpa: Dual-Pass Adapter (teacher-free). Frozen PRETRAINED base = view "frz"; adapter branch "task" = T (logits + S_v4)
# ---------------------------------------------------------------------------

def run_dpa(args: argparse.Namespace) -> None:
    dev = get_device()
    seed_everything(args.seed)
    fast_train_mode(dev)
    dt = amp_dtype(dev)
    B = load_train_bundle(args.data_dir, args.cache_dir)
    bank = GpuImageBank(B["images"], dev)
    tr_idx, va_idx, y = B["tr_idx"], B["va_idx"], B["y"]
    rng = np.random.default_rng(args.seed)
    y_dev = torch.from_numpy(np.ascontiguousarray(y)).to(dev)
    crit = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    model = ZoobotMultiStageNet(num_classes=5, pretrained=True).to(dev).to(memory_format=CL)
    t0 = time.perf_counter()
    _linear_probe(model, bank, tr_idx, y_dev, rng, args.lp_epochs, args.bs, crit, dev, dt)
    vl, va, vf = _eval_closed(model, bank, va_idx, y[va_idx], dt)
    print(f"[{args.run}] LP {args.lp_epochs} ep ({time.perf_counter()-t0:.0f}s) | val_loss={vl:.4f} acc={va:.4f} f1={vf:.4f}", flush=True)

    net = MultiBranchZoobot(model)  # freezes the pretrained base + its LP head (this is the "frz" view)
    net.add_branch("task", rank=args.rank, alpha=2.0 * args.rank, dw_delta=args.dw_delta, stem_delta=args.dw_delta,
                   own_bn=True, head=True)
    with torch.no_grad():
        net.branch_heads["task"].load_state_dict({k: v.detach().cpu() for k, v in net.head.state_dict().items()})
    net.set_roles({"T": "task", "frz": None})
    n_el = net.count_inference_elements()
    assert n_el <= MAX_INFERENCE_PARAMS, f"{n_el:,} > 5M: lower --rank"
    net = net.to(dev).to(memory_format=CL)
    print(f"[{args.run}] frozen pretrained base + task(r={args.rank}, dw={args.dw_delta}, own BN, own head) -> "
          f"{n_el:,}/{MAX_INFERENCE_PARAMS:,} elems", flush=True)

    pg = net.branch_parameters("task")
    opt = torch.optim.AdamW([
        {"params": pg["lora"], "lr": args.lr_lora, "weight_decay": 1e-4},
        {"params": pg["dense"], "lr": args.lr_dense, "weight_decay": 1e-4},
        {"params": pg["bn"], "lr": args.lr_dense, "weight_decay": 0.0},
        {"params": pg["head"], "lr": args.lr_lora, "weight_decay": 1e-2},
    ])
    base_lrs = [g["lr"] for g in opt.param_groups]
    train_params = pg["lora"] + pg["dense"] + pg["bn"] + pg["head"]
    bn_bufs = [b for m in net.branch_bn_modules("task") for b in (m.running_mean, m.running_var)]
    ema = TensorEMA(train_params + bn_bufs, decay=args.ema)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda" and dt == torch.float16))
    spe = len(tr_idx) // args.bs
    total, warm, step = spe * args.epochs, spe * args.warmup_epochs, 0

    @torch.no_grad()
    def _val() -> tuple[float, float, float]:
        net.eval()
        lgs = []
        for bi in seq_batches(va_idx, 128):
            x = eval_prep(bank.batch01(bi)).contiguous(memory_format=CL)
            with torch.autocast(device_type=dev.type, dtype=dt, enabled=dev.type == "cuda"):
                lgs.append(net.forward_multilayer(x, branch="task")["logits"].float())
        lg = torch.cat(lgs).cpu()
        pred = lg.argmax(-1).numpy()
        yv = y[va_idx]
        return float(F.cross_entropy(lg, torch.as_tensor(yv))), float(np.mean(pred == yv)), float(f1_score(yv, pred, average="macro"))

    best = (-1.0, float("inf"))
    best_state, hist = None, []
    for ep in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        net.train()
        run_ce = 0.0
        for bi in epoch_batches(tr_idx, args.bs, rng):
            x = train_aug(bank.batch01(bi)).contiguous(memory_format=CL)
            with torch.autocast(device_type=dev.type, dtype=dt, enabled=dev.type == "cuda"):
                logits = net.forward_multilayer(x, branch="task")["logits"]
            loss = crit(logits.float(), y_dev[torch.as_tensor(bi, device=dev)])
            run_ce += float(loss.detach())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            scaler.step(opt)
            scaler.update()
            m = cosine_mult(step, total, warm)
            for g, b0 in zip(opt.param_groups, base_lrs):
                g["lr"] = b0 * m
            step += 1
            ema.update()
        ema.swap()
        vl, va, vf = _val()
        ema.swap()
        hist.append({"ep": ep, "ce": run_ce / spe, "val_loss": vl, "val_acc": va, "val_f1": vf})
        print(f"[{args.run}] DPA ep {ep:02d}/{args.epochs} ({time.perf_counter()-t0:.0f}s) | ce={run_ce/spe:.4f} "
              f"| EMA val_loss={vl:.4f} acc={va:.4f} f1={vf:.4f}", flush=True)
        if vf > best[0] or (vf == best[0] and vl < best[1]):
            best = (vf, vl)
            best_state = [s_.clone() for s_ in ema.shadow]
    assert best_state is not None
    with torch.no_grad():
        for t, s_ in zip(ema.src, best_state):
            t.copy_(s_)
    net.eval()
    inductive_bn_refresh(lambda x: net.forward_multilayer(x, branch="task"), net.branch_bn_modules("task"), bank, tr_idx)
    net.eval()
    finalize_run(args, net, bank, B, views=["frz"], active_fusion="S_frz_core",
                 summary={"mode": "dpa", "args": vars(args) | {"data_dir": str(args.data_dir)}, "best_val_f1": best[0],
                          "history": hist})


# ---------------------------------------------------------------------------
# ssv: label-free, teacher-free second view (VICReg on two augmented views) on top of a frozen `ft` run
# ---------------------------------------------------------------------------

def vicreg_loss(za: torch.Tensor, zb: torch.Tensor, w_sim: float, w_var: float, w_cov: float) -> tuple[torch.Tensor, dict[str, float]]:
    za, zb = za.float(), zb.float()
    n, d = za.shape
    sim = F.mse_loss(za, zb)

    def _var(z: torch.Tensor) -> torch.Tensor:
        return F.relu(1.0 - torch.sqrt(z.var(dim=0) + 1e-4)).mean()

    def _cov(z: torch.Tensor) -> torch.Tensor:
        z = z - z.mean(dim=0)
        c = (z.T @ z) / (n - 1)
        off = c - torch.diag(torch.diag(c))
        return off.pow(2).sum() / d

    var = 0.5 * (_var(za) + _var(zb))
    cov = _cov(za) + _cov(zb)
    loss = w_sim * sim + w_var * var + w_cov * cov
    return loss, {"sim": float(sim.detach()), "var": float(var.detach()), "cov": float(cov.detach())}


def run_ssv(args: argparse.Namespace) -> None:
    dev = get_device()
    seed_everything(args.seed)
    fast_train_mode(dev)
    dt = amp_dtype(dev)
    B = load_train_bundle(args.data_dir, args.cache_dir)
    bank = GpuImageBank(B["images"], dev)
    tr_idx, va_idx = B["tr_idx"], B["va_idx"]
    rng = np.random.default_rng(args.seed)

    src = args.weights_dir / args.from_run / "model.safetensors"
    from safetensors import safe_open
    with safe_open(str(src), framework="pt") as f:
        meta = dict(f.metadata())
    net = MultiBranchZoobot.from_export(load_file(str(src)), meta)
    assert not net.branch_specs, "--from-run must be a plain `ft` run"
    net.add_branch("ssv", rank=args.rank, alpha=2.0 * args.rank, dw_delta=args.dw_delta, stem_delta=args.dw_delta,
                   own_bn=True, head=False)
    n_el = net.count_inference_elements()
    assert n_el <= MAX_INFERENCE_PARAMS, f"{n_el:,} > 5M: lower --rank"
    net = net.to(dev).to(memory_format=CL)
    print(f"[{args.run}] base={args.from_run} + ssv(r={args.rank}, dw={args.dw_delta}) -> {n_el:,}/{MAX_INFERENCE_PARAMS:,} elems", flush=True)

    # training-only projector (discarded: not part of `net`, never exported)
    proj = nn.Sequential(nn.Linear(2 * net.num_features, 1024), nn.BatchNorm1d(1024), nn.ReLU(inplace=True),
                         nn.Linear(1024, 512)).to(dev)
    pg = net.branch_parameters("ssv")
    opt = torch.optim.AdamW([
        {"params": pg["lora"], "lr": args.lr_lora, "weight_decay": 1e-4},
        {"params": pg["dense"], "lr": args.lr_dense, "weight_decay": 1e-4},
        {"params": pg["bn"], "lr": args.lr_dense, "weight_decay": 0.0},
        {"params": list(proj.parameters()), "lr": args.lr_lora, "weight_decay": 1e-4},
    ])
    base_lrs = [g["lr"] for g in opt.param_groups]
    train_params = pg["lora"] + pg["dense"] + pg["bn"]
    bn_bufs = [b for m in net.branch_bn_modules("ssv") for b in (m.running_mean, m.running_var)]
    ema = TensorEMA(train_params + bn_bufs, decay=args.ema)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda" and dt == torch.float16))
    spe = len(tr_idx) // args.bs
    total, warm, step = spe * args.epochs, spe, 0

    def _embed(x: torch.Tensor) -> torch.Tensor:
        o = net.forward_multilayer(x.contiguous(memory_format=CL), branch="ssv")
        return proj(torch.cat([o["emb_final"], o["emb_ctr"]], dim=1))

    hist = []
    for ep in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        net.train()
        proj.train()
        run = {"sim": 0.0, "var": 0.0, "cov": 0.0}
        for bi in epoch_batches(tr_idx, args.bs, rng):
            x01 = bank.batch01(bi)
            xa, xb = paired_mix(train_aug(x01), train_aug(x01), p=args.mix_p, alpha=args.mix_alpha)
            with torch.autocast(device_type=dev.type, dtype=dt, enabled=dev.type == "cuda"):
                za, zb = _embed(xa), _embed(xb)
            loss, parts = vicreg_loss(za, zb, args.w_sim, args.w_var, args.w_cov)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            scaler.step(opt)
            scaler.update()
            m = cosine_mult(step, total, warm)
            for g, b0 in zip(opt.param_groups, base_lrs):
                g["lr"] = b0 * m
            step += 1
            ema.update()
            for k in run:
                run[k] += parts[k]
        hist.append({"ep": ep, **{k: v / spe for k, v in run.items()}})
        print(f"[{args.run}] SSV ep {ep:02d}/{args.epochs} ({time.perf_counter()-t0:.0f}s) | " +
              " ".join(f"{k}={v/spe:.4f}" for k, v in run.items()), flush=True)
    ema.swap()  # use the final EMA weights (no val-based selection: the objective has no clean held-out proxy)
    net.eval()
    inductive_bn_refresh(lambda x: net.forward_multilayer(x, branch="ssv"), net.branch_bn_modules("ssv"), bank, tr_idx)
    net.eval()
    finalize_run(args, net, bank, B, views=["ssv"], active_fusion="S_ssv_core",
                 summary={"mode": "ssv", "args": vars(args) | {"data_dir": str(args.data_dir)}, "history": hist})


# ---------------------------------------------------------------------------
# fdv (teacher-based, BANNED in the final submission; kept for the v5 record)
# ---------------------------------------------------------------------------

def run_fdv(args: argparse.Namespace) -> None:
    dev = get_device()
    seed_everything(args.seed)
    fast_train_mode(dev)
    dt = amp_dtype(dev)
    B = load_train_bundle(args.data_dir, args.cache_dir)
    bank = GpuImageBank(B["images"], dev)
    tr_idx, va_idx = B["tr_idx"], B["va_idx"]
    rng = np.random.default_rng(args.seed)

    src = args.weights_dir / args.from_run / "model.safetensors"
    from safetensors import safe_open
    with safe_open(str(src), framework="pt") as f:
        meta = dict(f.metadata())
    net = MultiBranchZoobot.from_export(load_file(str(src)), meta)
    assert not net.branch_specs, "--from-run must be a plain `ft` run"
    net.add_branch("fdv", rank=args.rank, alpha=2.0 * args.rank, dw_delta=args.dw_delta, stem_delta=args.dw_delta,
                   own_bn=True, head=False)
    n_el = net.count_inference_elements()
    assert n_el <= MAX_INFERENCE_PARAMS, f"{n_el:,} > 5M: lower --rank"
    net = net.to(dev).to(memory_format=CL)
    print(f"[{args.run}] base={args.from_run} + fdv(r={args.rank}, dw={args.dw_delta}) -> {n_el:,}/{MAX_INFERENCE_PARAMS:,} elems", flush=True)

    teachers = TeacherSet(args.teacher.split(","), dev)
    teachers.fit_stats(bank, tr_idx)
    proj = nn.Linear(net.num_features, teachers.dim).to(dev)
    pg = net.branch_parameters("fdv")
    opt = torch.optim.AdamW([
        {"params": pg["lora"], "lr": args.lr_lora, "weight_decay": 1e-4},
        {"params": pg["dense"], "lr": args.lr_dense, "weight_decay": 1e-4},
        {"params": pg["bn"], "lr": args.lr_dense, "weight_decay": 0.0},
        {"params": list(proj.parameters()), "lr": args.lr_lora, "weight_decay": 1e-4},
    ])
    base_lrs = [g["lr"] for g in opt.param_groups]
    train_params = pg["lora"] + pg["dense"] + pg["bn"]
    bn_bufs = [b for m in net.branch_bn_modules("fdv") for b in (m.running_mean, m.running_var)]
    ema = TensorEMA(train_params + list(proj.parameters()) + bn_bufs, decay=args.ema)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda" and dt == torch.float16))
    spe = len(tr_idx) // args.bs
    total, warm, step = spe * args.epochs, spe, 0

    @torch.no_grad()
    def _val() -> dict[str, float]:
        net.eval()
        tot = {"rel": 0.0, "cos": 0.0}
        nb = 0
        for bi in seq_batches(va_idx, args.bs):
            if len(bi) < 16:
                continue
            x = eval_prep(bank.batch01(bi))
            tgt = teachers.target(x)
            with torch.autocast(device_type=dev.type, dtype=dt, enabled=dev.type == "cuda"):
                o = net.forward_multilayer(x.contiguous(memory_format=CL), branch="fdv")
            _, parts = distill_loss(o["emb_final"], o["emb_ctr"], tgt, proj, args.w_rel, args.w_cos)
            for k in tot:
                tot[k] += parts[k]
            nb += 1
        return {k: v / max(nb, 1) for k, v in tot.items()}

    v0 = _val()
    print(f"[{args.run}] init (M == T) val rel={v0['rel']:.4f} cos={v0['cos']:.4f}", flush=True)
    best, best_state, hist = float("inf"), None, [{"ep": 0, **v0}]
    for ep in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        net.train()
        run = {"rel": 0.0, "cos": 0.0}
        for bi in epoch_batches(tr_idx, args.bs, rng):
            x = mixup_unlabeled(train_aug(bank.batch01(bi)), p=args.mix_p, alpha=args.mix_alpha)
            tgt = teachers.target(x)
            with torch.autocast(device_type=dev.type, dtype=dt, enabled=dev.type == "cuda"):
                o = net.forward_multilayer(x.contiguous(memory_format=CL), branch="fdv")
            loss, parts = distill_loss(o["emb_final"], o["emb_ctr"], tgt, proj, args.w_rel, args.w_cos)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            scaler.step(opt)
            scaler.update()
            m = cosine_mult(step, total, warm)
            for g, b in zip(opt.param_groups, base_lrs):
                g["lr"] = b * m
            step += 1
            ema.update()
            for k in run:
                run[k] += parts[k]
        ema.swap()
        v = _val()
        ema.swap()
        score = args.w_rel * v["rel"] + args.w_cos * v["cos"]
        hist.append({"ep": ep, **{f"tr_{k}": r / spe for k, r in run.items()}, **v})
        print(f"[{args.run}] ep {ep:02d}/{args.epochs} ({time.perf_counter()-t0:.0f}s) | train rel={run['rel']/spe:.4f} "
              f"cos={run['cos']/spe:.4f} | EMA val rel={v['rel']:.4f} cos={v['cos']:.4f}", flush=True)
        if score < best:
            best = score
            best_state = [s.clone() for s in ema.shadow]
    assert best_state is not None
    with torch.no_grad():
        for t, s in zip(ema.src, best_state):
            t.copy_(s)
    del teachers
    net.eval()
    inductive_bn_refresh(lambda x: net.forward_multilayer(x, branch="fdv"), net.branch_bn_modules("fdv"), bank, tr_idx)
    net.eval()
    finalize_run(args, net, bank, B, views=["fdv"], active_fusion="S_fdv_core",
                 summary={"mode": "fdv", "args": vars(args) | {"data_dir": str(args.data_dir)}, "best_val_distill": best,
                          "history": hist})


# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("ft", "fdv", "dpa", "ssv"):
        s = sub.add_parser(name)
        s.add_argument("--run", required=True)
        s.add_argument("--seed", type=int, default=42)
        s.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
        s.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
        s.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS_DIR)
        s.add_argument("--outputs-dir", type=Path, default=DEFAULT_OUTPUTS_DIR)
        s.add_argument("--w-rel", type=float, default=5.0)
        s.add_argument("--w-cos", type=float, default=1.0)
        if name == "ft":
            s.add_argument("--lp-epochs", type=int, default=15)
            s.add_argument("--ft-epochs", type=int, default=10)
            s.add_argument("--warmup-epochs", type=int, default=1)
            s.add_argument("--bs", type=int, default=64)
            s.add_argument("--lr", type=float, default=1.5e-4)
            s.add_argument("--llrd", type=float, default=0.80)
            s.add_argument("--wd", type=float, default=0.05)
            s.add_argument("--ema", type=float, default=0.996)
            s.add_argument("--label-smoothing", type=float, default=0.05)
            s.add_argument("--anchor-teacher", default="none", help="none | nano | base | nano,base")
            s.add_argument("--anchor-w", type=float, default=0.0)
        elif name == "dpa":
            s.add_argument("--lp-epochs", type=int, default=15)
            s.add_argument("--epochs", type=int, default=12)
            s.add_argument("--warmup-epochs", type=int, default=1)
            s.add_argument("--bs", type=int, default=64)
            s.add_argument("--rank", type=int, default=12)
            s.add_argument("--dw-delta", action=argparse.BooleanOptionalAction, default=True)
            s.add_argument("--lr-lora", type=float, default=1e-3)
            s.add_argument("--lr-dense", type=float, default=2e-4)
            s.add_argument("--ema", type=float, default=0.996)
            s.add_argument("--label-smoothing", type=float, default=0.05)
        elif name == "ssv":
            s.add_argument("--from-run", required=True)
            s.add_argument("--rank", type=int, default=12)
            s.add_argument("--dw-delta", action=argparse.BooleanOptionalAction, default=True)
            s.add_argument("--epochs", type=int, default=12)
            s.add_argument("--bs", type=int, default=96)
            s.add_argument("--lr-lora", type=float, default=1e-3)
            s.add_argument("--lr-dense", type=float, default=2e-4)
            s.add_argument("--ema", type=float, default=0.995)
            s.add_argument("--mix-p", type=float, default=0.5)
            s.add_argument("--mix-alpha", type=float, default=1.0)
            s.add_argument("--w-sim", type=float, default=25.0)
            s.add_argument("--w-var", type=float, default=25.0)
            s.add_argument("--w-cov", type=float, default=1.0)
        else:
            s.add_argument("--from-run", required=True)
            s.add_argument("--teacher", default="nano", help="nano | base | nano,base")
            s.add_argument("--rank", type=int, default=12)
            s.add_argument("--dw-delta", action=argparse.BooleanOptionalAction, default=True)
            s.add_argument("--epochs", type=int, default=20)
            s.add_argument("--bs", type=int, default=96)
            s.add_argument("--lr-lora", type=float, default=1e-3)
            s.add_argument("--lr-dense", type=float, default=2e-4)
            s.add_argument("--ema", type=float, default=0.995)
            s.add_argument("--mix-p", type=float, default=0.5)
            s.add_argument("--mix-alpha", type=float, default=1.0)
    return p.parse_args()


def main() -> None:
    run_ood_sign_assertions()
    args = parse_args()
    t0 = time.perf_counter()
    print(f"[train_v5] {args.cmd} run={args.run} device={get_device()} (STRICTLY TEST-FREE)", flush=True)
    {"ft": run_ft, "fdv": run_fdv, "dpa": run_dpa, "ssv": run_ssv}[args.cmd](args)
    print(f"[train_v5] {args.run} done in {(time.perf_counter()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
