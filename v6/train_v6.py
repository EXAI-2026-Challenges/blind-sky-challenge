"""v6 STRICTLY TEST-FREE & LEAKAGE-FREE Multi-Branch Trainer.

Subcommands:
  ft   : Exact albumentations cv2.INTER_CUBIC champion recipe from base/zoobot_efficientnet_b0.safetensors
         (tr=8000, es=500 early stop, cal=1500 untouched).
  ftd  : Candidate A (4,992,808 <= 5M): Freezes base Pass T (bit-identical), trains branch `ftd`
         (r=16 all 1x1 + dw_delta + own_bn + head) via CE + Logit KL + Relational CL2N Gram + Cosine
         from a training-only FT ConvNeXt teacher (tr=8000, es=500, cal=1500 untouched!).
  dual : Candidate B (4,894,009 <= 5M): Freezes base Pass T, trains BOTH `ftd` (r=8 + own_bn + head,
         FT ConvNeXt teacher) AND `fdv` (r=8 + own_bn, Frozen ConvNeXt teacher), early-stopped on es=500.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from sklearn.metrics import f1_score
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import DEFAULT_CACHE_DIR, DEFAULT_DATA_DIR, DEFAULT_OUTPUTS_DIR, DEFAULT_WEIGHTS_DIR, KNOWN_CLASSES, MAX_INFERENCE_PARAMS
from models import ZoobotMultiStageNet
from ood_scoring import run_ood_sign_assertions
from v5.branch_net import ModelEMA, MultiBranchZoobot, TensorEMA, llrd_param_groups
from v5.gpu_data import mixup_unlabeled
from v5.teachers import TEACHERS, load_teacher, teacher_embed
from v6.common import (
    amp_dtype,
    cosine_mult,
    extract_multibranch_alb,
    fast_train_mode,
    get_device,
    load_train_bundle_v6,
    make_v6_loaders,
    save_feats_v6,
    seed_everything,
    write_json,
)
from v6.ood_v6 import fit_v6, save_bank_v6
from v6.train_teacher import load_ft_teacher

CL = torch.channels_last


def _cl2n(z: torch.Tensor) -> torch.Tensor:
    return F.normalize(z - z.mean(0, keepdim=True), dim=1)


def relational_loss(s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    gs, gt = _cl2n(s.float()), _cl2n(t.float())
    return ((gs @ gs.T - gt @ gt.T) ** 2).mean()


@torch.no_grad()
def _inductive_bn_refresh_loader(fwd, bn_modules: list[nn.Module], loader, device: torch.device) -> None:
    saved = []
    for m in bn_modules:
        m.reset_running_stats()
        saved.append((m, m.momentum, m.training))
        m.momentum = None
        m.train()
    for batch in loader:
        x = batch[0].to(device, non_blocking=True)
        fwd(x)
    for m, mom, tr in saved:
        m.momentum = mom
        m.train(tr)


def _load_base_net(args: argparse.Namespace) -> MultiBranchZoobot:
    if args.init_base_weights is not None:
        sd = load_file(str(args.init_base_weights), device="cpu")
        plain = ZoobotMultiStageNet(num_classes=len(KNOWN_CLASSES), pretrained=False)
        plain.load_inference_state_dict(sd)
        return MultiBranchZoobot(plain)
    src = args.weights_dir / args.from_run / "model.safetensors"
    with safe_open(str(src), framework="pt") as f:
        meta = dict(f.metadata() or {})
    net = MultiBranchZoobot.from_export(load_file(str(src), device="cpu"), meta)
    assert not net.branch_specs, "--from-run must be a plain `ft` run"
    return net


def _snapshot_base_checksum(net: MultiBranchZoobot) -> dict[str, torch.Tensor]:
    out = {}
    for k, v in net.state_dict().items():
        if ".lora_A." not in k and ".lora_B." not in k and ".delta." not in k and ".branches." not in k and not k.startswith("branch_heads."):
            out[k] = v.detach().cpu().clone()
    return out


def _assert_base_untouched(net: MultiBranchZoobot, snap: dict[str, torch.Tensor]) -> None:
    sd = net.state_dict()
    max_diff = 0.0
    for k, v0 in snap.items():
        d = float((sd[k].detach().cpu().float() - v0.float()).abs().max())
        if d > max_diff:
            max_diff = d
    assert max_diff == 0.0, f"CRITICAL BUG: Base Pass T mutated by {max_diff:.3e}!"


def finalize_v6(
    args: argparse.Namespace, net: MultiBranchZoobot, B: dict, views: list[str],
    active_fusion: str, summary: dict, device: torch.device
) -> None:
    net = net.to(memory_format=torch.contiguous_format).eval()
    run_w = args.weights_dir / args.run
    run_o = args.outputs_dir / args.run
    sd, meta = net.export()
    n_el = int(meta["elements"])
    assert n_el <= MAX_INFERENCE_PARAMS, f"Compliance failure: {n_el:,} > {MAX_INFERENCE_PARAMS:,}"
    run_w.mkdir(parents=True, exist_ok=True)
    save_file(sd, str(run_w / "model.safetensors"), metadata=meta)

    t0 = time.perf_counter()
    branches: list[str | None] = [None] + list(views)
    tr = extract_multibranch_alb(net, B["images"], B["tr_pool"], branches, device, batch_size=64, num_workers=4)
    cal = extract_multibranch_alb(net, B["images"], B["cal_idx"], branches, device, batch_size=64, num_workers=4)
    y_tr, y_cal = B["y"][B["tr_pool"]], B["y"][B["cal_idx"]]
    tr_a, cal_a = B["astro"][B["tr_pool"]], B["astro"][B["cal_idx"]]

    scorer, cal_blocks = fit_v6(tr, cal, tr_a, cal_a, y_tr, y_cal, views)
    pred_t = cal["T"]["logits"].argmax(-1)
    pred_ens, _ = scorer.predict_closed(cal)
    acc_t = float(np.mean(pred_t == y_cal))
    acc_ens = float(np.mean(pred_ens == y_cal))
    acc_ftd = float(np.mean(cal["ftd"]["logits"].argmax(-1) == y_cal)) if ("ftd" in cal and "logits" in cal["ftd"]) else None
    print(
        f"[{args.run}] fp32 8xD4 alb extraction {time.perf_counter()-t0:.0f}s | "
        f"cal_acc T={acc_t:.4f}" + (f" ftd={acc_ftd:.4f} ens={acc_ens:.4f}" if acc_ftd is not None else ""),
        flush=True,
    )

    taus = save_bank_v6(
        run_w / "train_bank.safetensors", scorer, tr, tr_a, y_tr, cal_blocks,
        model_filename="model.safetensors", run_name=args.run, active_fusion=active_fusion,
    )
    save_feats_v6(
        run_o / "feats_trcal.npz",
        {f"tr_{v}": d for v, d in tr.items()} | {f"cal_{v}": d for v, d in cal.items()},
        y_tr=y_tr, y_cal=y_cal, tr_astro=tr_a, cal_astro=cal_a,
    )
    summary.update({
        "run": args.run, "elements": n_el, "headroom": MAX_INFERENCE_PARAMS - n_el,
        "views": views, "active_fusion": active_fusion,
        "cal_acc_T_8xd4": acc_t, "cal_acc_ftd_8xd4": acc_ftd, "cal_acc_ens_8xd4": acc_ens,
        "temps": scorer.temps, "taus_q92": taus,
    })
    write_json(run_o / "train_summary.json", summary)
    print(f"[{args.run}] exported {n_el:,}/{MAX_INFERENCE_PARAMS:,} elems (PASS) + leak-free bank", flush=True)


def _train_ftd_branch(
    net: MultiBranchZoobot, teacher_ckpt: Path, teacher_name: str, B: dict,
    rank: int, dw_delta: bool, epochs: int, bs: int, lr_lora: float, lr_dense: float,
    w_ce: float, w_kl: float, w_rel: float, w_cos: float, t_kd: float, ema_decay: float,
    device: torch.device, tag: str,
) -> dict:
    dt = amp_dtype(device)
    _, _, arch, t_dim = TEACHERS[teacher_name]
    net.add_branch("ftd", rank=rank, alpha=2.0 * rank, dw_delta=dw_delta, stem_delta=dw_delta, own_bn=True, head=True, num_classes=len(KNOWN_CLASSES))
    n_el = net.count_inference_elements()
    assert n_el <= MAX_INFERENCE_PARAMS, f"{n_el:,} > 5M!"
    net = net.to(device).to(memory_format=CL)
    print(f"[{tag}] added ftd(r={rank}, dw={dw_delta}, head=True) -> {n_el:,}/{MAX_INFERENCE_PARAMS:,} elems", flush=True)

    teacher = load_ft_teacher(teacher_ckpt, arch, device)
    tr_loader = make_v6_loaders(B["images"], B["tr_idx"], B["y"], train=True, batch_size=bs, num_workers=4, drop_last=True)
    tr_ev_loader = make_v6_loaders(B["images"], B["tr_pool"], B["y"], train=False, batch_size=128, num_workers=4)
    es_loader = make_v6_loaders(B["images"], B["es_idx"], B["y"], train=False, batch_size=64, num_workers=4)

    # Fit teacher embedding mean/std strictly on tr_idx
    t_embs = []
    with torch.no_grad():
        for batch in make_v6_loaders(B["images"], B["tr_idx"], B["y"], train=False, batch_size=128, num_workers=4):
            x = batch[0].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=dt, enabled=(device.type == "cuda")):
                t_embs.append(teacher.forward_all(x)["emb_final"].float().cpu())
    z_all = torch.cat(t_embs, 0)
    t_mu = z_all.mean(0).to(device)
    t_sd = z_all.std(0).clamp_min(1e-4).to(device)

    proj = nn.Linear(net.num_features, t_dim).to(device)
    pg = net.branch_parameters("ftd")
    opt = torch.optim.AdamW([
        {"params": pg["lora"], "lr": lr_lora, "weight_decay": 1e-4},
        {"params": pg["dense"], "lr": lr_dense, "weight_decay": 1e-4},
        {"params": pg["bn"], "lr": lr_dense, "weight_decay": 0.0},
        {"params": pg["head"], "lr": lr_lora, "weight_decay": 1e-2},
        {"params": list(proj.parameters()), "lr": lr_lora, "weight_decay": 1e-4},
    ])
    base_lrs = [g["lr"] for g in opt.param_groups]
    train_params = pg["lora"] + pg["dense"] + pg["bn"] + pg["head"]
    bn_bufs = [b for m in net.branch_bn_modules("ftd") for b in (m.running_mean, m.running_var)]
    ema = TensorEMA(train_params + list(proj.parameters()) + bn_bufs, decay=ema_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and dt == torch.float16))
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    spe = len(tr_loader)
    total, warm, step = spe * epochs, spe, 0

    def _step_losses(o: dict, to: dict, yb: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        tf = (to["emb_final"].float() - t_mu) / t_sd
        tc = (to["emb_ctr"].float() - t_mu) / t_sd
        l_ce = crit(o["logits"].float(), yb)
        l_kl = F.kl_div(
            F.log_softmax(o["logits"].float() / t_kd, dim=1),
            F.softmax(to["logits"].float() / t_kd, dim=1),
            reduction="batchmean",
        ) * (t_kd ** 2)
        l_rel = relational_loss(o["emb_final"], tf) + 0.5 * relational_loss(o["emb_ctr"], tc)
        l_cos = 1.0 - F.cosine_similarity(proj(o["emb_final"].float()), tf, dim=1).mean()
        loss = w_ce * l_ce + w_kl * l_kl + w_rel * l_rel + w_cos * l_cos
        return loss, {"ce": float(l_ce.detach()), "kl": float(l_kl.detach()), "rel": float(l_rel.detach()), "cos": float(l_cos.detach())}

    @torch.no_grad()
    def _eval_es() -> dict[str, float]:
        net.eval()
        acc_m = {"ce": 0.0, "kl": 0.0, "rel": 0.0, "cos": 0.0}
        lgs, ys, nb = [], [], 0
        for batch in es_loader:
            x = batch[0].to(device, non_blocking=True)
            yb = batch[1].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=dt, enabled=(device.type == "cuda")):
                to = teacher.forward_all(x)
                o = net.forward_multilayer(x.contiguous(memory_format=CL), branch="ftd")
            _, parts = _step_losses(o, to, yb)
            for k in acc_m:
                acc_m[k] += parts[k]
            lgs.append(o["logits"].float().cpu())
            ys.append(batch[1])
            nb += 1
        out = {k: v / max(nb, 1) for k, v in acc_m.items()}
        pred = torch.cat(lgs, 0).argmax(-1).numpy()
        yt = torch.cat(ys, 0).numpy()
        out["es_acc"] = float(np.mean(pred == yt))
        out["es_score"] = w_ce * out["ce"] + w_kl * out["kl"] + w_rel * out["rel"] + w_cos * out["cos"]
        return out

    best, best_state, hist = float("inf"), None, []
    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        net.train()
        run_m = {"ce": 0.0, "kl": 0.0, "rel": 0.0, "cos": 0.0}
        for batch in tr_loader:
            x = batch[0].to(device, non_blocking=True)
            yb = batch[1].to(device, non_blocking=True)
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=dt, enabled=(device.type == "cuda")):
                to = teacher.forward_all(x)
            with torch.autocast(device_type=device.type, dtype=dt, enabled=(device.type == "cuda")):
                o = net.forward_multilayer(x.contiguous(memory_format=CL), branch="ftd")
                loss, parts = _step_losses(o, to, yb)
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
            for k in run_m:
                run_m[k] += parts[k]
        ema.swap()
        es = _eval_es()
        ema.swap()
        hist.append({"ep": ep, **{f"tr_{k}": v / spe for k, v in run_m.items()}, **es})
        print(
            f"[{tag}:ftd] ep {ep:02d}/{epochs} ({time.perf_counter()-t0:.0f}s) | "
            f"tr kl={run_m['kl']/spe:.4f} rel={run_m['rel']/spe:.4f} cos={run_m['cos']/spe:.4f} | "
            f"es acc={es['es_acc']:.4f} kl={es['kl']:.4f} rel={es['rel']:.4f} cos={es['cos']:.4f}",
            flush=True,
        )
        if es["es_score"] < best:
            best = es["es_score"]
            best_state = [s.clone() for s in ema.shadow]

    assert best_state is not None
    with torch.no_grad():
        for t, s in zip(ema.src, best_state):
            t.copy_(s)
    del teacher
    net.eval()
    _inductive_bn_refresh_loader(
        lambda x: net.forward_multilayer(x.contiguous(memory_format=CL), branch="ftd"),
        net.branch_bn_modules("ftd"), tr_ev_loader, device,
    )
    net.eval()
    return {"best_es_score": best, "history": hist}


def _train_fdv_branch(
    net: MultiBranchZoobot, teacher_name: str, B: dict,
    rank: int, dw_delta: bool, epochs: int, bs: int, lr_lora: float, lr_dense: float,
    mix_p: float, w_rel: float, w_cos: float, ema_decay: float, device: torch.device, tag: str,
) -> dict:
    dt = amp_dtype(device)
    _, _, _, t_dim = TEACHERS[teacher_name]
    net.add_branch("fdv", rank=rank, alpha=2.0 * rank, dw_delta=dw_delta, stem_delta=dw_delta, own_bn=True, head=False)
    n_el = net.count_inference_elements()
    assert n_el <= MAX_INFERENCE_PARAMS, f"{n_el:,} > 5M!"
    net = net.to(device).to(memory_format=CL)
    print(f"[{tag}] added fdv(r={rank}, dw={dw_delta}, head=False) -> {n_el:,}/{MAX_INFERENCE_PARAMS:,} elems", flush=True)

    teacher = load_teacher(teacher_name, device)
    tr_loader = make_v6_loaders(B["images"], B["tr_idx"], B["y"], train=True, batch_size=bs, num_workers=4, drop_last=True)
    tr_ev_loader = make_v6_loaders(B["images"], B["tr_pool"], B["y"], train=False, batch_size=128, num_workers=4)
    es_loader = make_v6_loaders(B["images"], B["es_idx"], B["y"], train=False, batch_size=64, num_workers=4)

    t_embs = []
    with torch.no_grad():
        for batch in make_v6_loaders(B["images"], B["tr_idx"], B["y"], train=False, batch_size=128, num_workers=4):
            x = batch[0].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=dt, enabled=(device.type == "cuda")):
                t_embs.append(teacher_embed(teacher, x)["emb_final"].float().cpu())
    z_all = torch.cat(t_embs, 0)
    t_mu = z_all.mean(0).to(device)
    t_sd = z_all.std(0).clamp_min(1e-4).to(device)

    proj = nn.Linear(net.num_features, t_dim).to(device)
    pg = net.branch_parameters("fdv")
    opt = torch.optim.AdamW([
        {"params": pg["lora"], "lr": lr_lora, "weight_decay": 1e-4},
        {"params": pg["dense"], "lr": lr_dense, "weight_decay": 1e-4},
        {"params": pg["bn"], "lr": lr_dense, "weight_decay": 0.0},
        {"params": list(proj.parameters()), "lr": lr_lora, "weight_decay": 1e-4},
    ])
    base_lrs = [g["lr"] for g in opt.param_groups]
    train_params = pg["lora"] + pg["dense"] + pg["bn"]
    bn_bufs = [b for m in net.branch_bn_modules("fdv") for b in (m.running_mean, m.running_var)]
    ema = TensorEMA(train_params + list(proj.parameters()) + bn_bufs, decay=ema_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and dt == torch.float16))
    spe = len(tr_loader)
    total, warm, step = spe * epochs, spe, 0

    def _dloss(o: dict, to: dict) -> tuple[torch.Tensor, dict[str, float]]:
        tf = (to["emb_final"].float() - t_mu) / t_sd
        tc = (to["emb_ctr"].float() - t_mu) / t_sd
        l_rel = relational_loss(o["emb_final"], tf) + 0.5 * relational_loss(o["emb_ctr"], tc)
        l_cos = 1.0 - F.cosine_similarity(proj(o["emb_final"].float()), tf, dim=1).mean()
        return w_rel * l_rel + w_cos * l_cos, {"rel": float(l_rel.detach()), "cos": float(l_cos.detach())}

    @torch.no_grad()
    def _eval_es() -> dict[str, float]:
        net.eval()
        tot = {"rel": 0.0, "cos": 0.0}
        nb = 0
        for batch in es_loader:
            x = batch[0].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=dt, enabled=(device.type == "cuda")):
                to = teacher_embed(teacher, x)
                o = net.forward_multilayer(x.contiguous(memory_format=CL), branch="fdv")
            _, parts = _dloss(o, to)
            for k in tot:
                tot[k] += parts[k]
            nb += 1
        out = {k: v / max(nb, 1) for k, v in tot.items()}
        out["es_score"] = w_rel * out["rel"] + w_cos * out["cos"]
        return out

    best, best_state, hist = float("inf"), None, []
    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        net.train()
        run_m = {"rel": 0.0, "cos": 0.0}
        for batch in tr_loader:
            x = mixup_unlabeled(batch[0].to(device, non_blocking=True), p=mix_p, alpha=1.0)
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=dt, enabled=(device.type == "cuda")):
                to = teacher_embed(teacher, x)
            with torch.autocast(device_type=device.type, dtype=dt, enabled=(device.type == "cuda")):
                o = net.forward_multilayer(x.contiguous(memory_format=CL), branch="fdv")
                loss, parts = _dloss(o, to)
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
            for k in run_m:
                run_m[k] += parts[k]
        ema.swap()
        es = _eval_es()
        ema.swap()
        hist.append({"ep": ep, **{f"tr_{k}": v / spe for k, v in run_m.items()}, **es})
        print(
            f"[{tag}:fdv] ep {ep:02d}/{epochs} ({time.perf_counter()-t0:.0f}s) | "
            f"tr rel={run_m['rel']/spe:.4f} cos={run_m['cos']/spe:.4f} | es rel={es['rel']:.4f} cos={es['cos']:.4f}",
            flush=True,
        )
        if es["es_score"] < best:
            best = es["es_score"]
            best_state = [s.clone() for s in ema.shadow]

    assert best_state is not None
    with torch.no_grad():
        for t, s in zip(ema.src, best_state):
            t.copy_(s)
    del teacher
    net.eval()
    _inductive_bn_refresh_loader(
        lambda x: net.forward_multilayer(x.contiguous(memory_format=CL), branch="fdv"),
        net.branch_bn_modules("fdv"), tr_ev_loader, device,
    )
    net.eval()
    return {"best_es_score": best, "history": hist}


def run_ft(args: argparse.Namespace) -> None:
    dev = get_device()
    seed_everything(args.seed)
    fast_train_mode(dev)
    dt = amp_dtype(dev)
    B = load_train_bundle_v6(args.data_dir, args.cache_dir, es_size=500, split_seed=args.seed)
    tr_loader = make_v6_loaders(B["images"], B["tr_idx"], B["y"], train=True, batch_size=args.bs, num_workers=4, drop_last=True)
    tr_ev_loader = make_v6_loaders(B["images"], B["tr_pool"], B["y"], train=False, batch_size=128, num_workers=4)
    es_loader = make_v6_loaders(B["images"], B["es_idx"], B["y"], train=False, batch_size=64, num_workers=4)

    model = ZoobotMultiStageNet(num_classes=len(KNOWN_CLASSES), pretrained=True).to(dev).to(memory_format=CL)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    @torch.no_grad()
    def _eval_es(m_eval: ZoobotMultiStageNet) -> tuple[float, float, float]:
        m_eval.eval()
        lgs, ys = [], []
        for batch in es_loader:
            x = batch[0].to(dev, non_blocking=True).contiguous(memory_format=CL)
            with torch.autocast(device_type=dev.type, dtype=dt, enabled=(dev.type == "cuda")):
                lgs.append(m_eval.head(m_eval.backbone(x)).float().cpu())
            ys.append(batch[1])
        lc, yc = torch.cat(lgs, 0), torch.cat(ys, 0)
        pred = lc.argmax(-1).numpy()
        yt = yc.numpy()
        return float(F.cross_entropy(lc, yc)), float(np.mean(pred == yt)), float(f1_score(yt, pred, average="macro"))

    for pr in model.backbone.parameters():
        pr.requires_grad_(False)
    lp_opt = torch.optim.AdamW(model.head.parameters(), lr=3e-3, weight_decay=1e-2)
    for _ in range(args.lp_epochs):
        model.eval()
        for batch in tr_loader:
            x = batch[0].to(dev, non_blocking=True).contiguous(memory_format=CL)
            yb = batch[1].to(dev, non_blocking=True)
            with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=dt, enabled=(dev.type == "cuda")):
                emb = model.backbone(x).float()
            loss = crit(model.head(emb), yb)
            lp_opt.zero_grad(set_to_none=True)
            loss.backward()
            lp_opt.step()
    es_l, es_a, es_f = _eval_es(model)
    print(f"[{args.run}] LP {args.lp_epochs}ep | es_loss={es_l:.4f} acc={es_a:.4f} f1={es_f:.4f}", flush=True)

    for pr in model.backbone.parameters():
        pr.requires_grad_(True)
    opt = torch.optim.AdamW(llrd_param_groups(model, args.lr, 0.05, args.llrd))
    base_lrs = [g["lr"] for g in opt.param_groups]
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda" and dt == torch.float16))
    ema = ModelEMA(model, decay=args.ema)
    spe = len(tr_loader)
    total, warm, step = spe * args.ft_epochs, spe, 0
    best, best_sd, hist = (-1.0, float("inf")), None, []
    for ep in range(1, args.ft_epochs + 1):
        t0 = time.perf_counter()
        model.train()
        run_ce = 0.0
        for batch in tr_loader:
            x = batch[0].to(dev, non_blocking=True).contiguous(memory_format=CL)
            yb = batch[1].to(dev, non_blocking=True)
            with torch.autocast(device_type=dev.type, dtype=dt, enabled=(dev.type == "cuda")):
                loss = crit(model.head(model.backbone(x)), yb)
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
        es_l, es_a, es_f = _eval_es(ema.module)
        hist.append({"ep": ep, "ce": run_ce / spe, "es_loss": es_l, "es_acc": es_a, "es_f1": es_f})
        print(f"[{args.run}] FT ep {ep:02d}/{args.ft_epochs} ({time.perf_counter()-t0:.0f}s) | ce={run_ce/spe:.4f} | es_loss={es_l:.4f} acc={es_a:.4f} f1={es_f:.4f}", flush=True)
        if es_f > best[0] or (es_f == best[0] and es_l < best[1]):
            best = (es_f, es_l)
            best_sd = {k: v.detach().clone() for k, v in ema.module.state_dict().items()}
    assert best_sd is not None
    model.load_state_dict(best_sd)
    del ema
    bn_mods = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    model.eval()
    _inductive_bn_refresh_loader(lambda x: model.backbone(x.contiguous(memory_format=CL)), bn_mods, tr_ev_loader, dev)
    model.eval()
    net = MultiBranchZoobot(model)
    finalize_v6(args, net, B, views=[], active_fusion="S_v4", summary={"mode": "v6_ft", "history": hist}, device=dev)


def run_ftd(args: argparse.Namespace) -> None:
    dev = get_device()
    seed_everything(args.seed)
    fast_train_mode(dev)
    B = load_train_bundle_v6(args.data_dir, args.cache_dir, es_size=500, split_seed=args.seed)
    net = _load_base_net(args)
    snap = _snapshot_base_checksum(net)
    ftd_sum = _train_ftd_branch(
        net, args.teacher_ckpt, args.teacher, B,
        rank=args.rank, dw_delta=args.dw_delta, epochs=args.epochs, bs=args.bs,
        lr_lora=args.lr_lora, lr_dense=args.lr_dense,
        w_ce=args.w_ce, w_kl=args.w_kl, w_rel=args.w_rel, w_cos=args.w_cos,
        t_kd=args.t_kd, ema_decay=args.ema, device=dev, tag=args.run,
    )
    _assert_base_untouched(net, snap)
    finalize_v6(args, net, B, views=["ftd"], active_fusion="S_ftd_core", summary={"mode": "v6_ftd", "ftd": ftd_sum}, device=dev)


def run_dual(args: argparse.Namespace) -> None:
    dev = get_device()
    seed_everything(args.seed)
    fast_train_mode(dev)
    B = load_train_bundle_v6(args.data_dir, args.cache_dir, es_size=500, split_seed=args.seed)
    net = _load_base_net(args)
    snap = _snapshot_base_checksum(net)
    ftd_sum = _train_ftd_branch(
        net, args.teacher_ckpt, args.teacher, B,
        rank=args.rank, dw_delta=False, epochs=args.epochs, bs=args.bs,
        lr_lora=args.lr_lora, lr_dense=args.lr_dense,
        w_ce=args.w_ce, w_kl=args.w_kl, w_rel=args.w_rel, w_cos=args.w_cos,
        t_kd=args.t_kd, ema_decay=args.ema, device=dev, tag=args.run,
    )
    _assert_base_untouched(net, snap)
    fdv_sum = _train_fdv_branch(
        net, args.teacher, B,
        rank=args.rank, dw_delta=False, epochs=args.fdv_epochs, bs=args.bs,
        lr_lora=args.lr_lora, lr_dense=args.lr_dense, mix_p=args.mix_p,
        w_rel=5.0, w_cos=1.0, ema_decay=args.ema, device=dev, tag=args.run,
    )
    _assert_base_untouched(net, snap)
    finalize_v6(
        args, net, B, views=["ftd", "fdv"], active_fusion="S_dual_safe",
        summary={"mode": "v6_dual", "ftd": ftd_sum, "fdv": fdv_sum}, device=dev,
    )


def main() -> None:
    run_ood_sign_assertions()
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("ft", "ftd", "dual"):
        s = sub.add_parser(name)
        s.add_argument("--run", required=True)
        s.add_argument("--seed", type=int, default=42)
        s.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
        s.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
        s.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS_DIR)
        s.add_argument("--outputs-dir", type=Path, default=DEFAULT_OUTPUTS_DIR)
        if name == "ft":
            s.add_argument("--lp-epochs", type=int, default=15)
            s.add_argument("--ft-epochs", type=int, default=10)
            s.add_argument("--bs", type=int, default=64)
            s.add_argument("--lr", type=float, default=1.5e-4)
            s.add_argument("--llrd", type=float, default=0.80)
            s.add_argument("--ema", type=float, default=0.996)
        else:
            s.add_argument("--from-run", default=None)
            s.add_argument("--init-base-weights", type=Path, default=None)
            s.add_argument("--teacher", default="nano", choices=["nano", "base"])
            s.add_argument("--teacher-ckpt", type=Path, required=True)
            s.add_argument("--rank", type=int, default=(16 if name == "ftd" else 8))
            s.add_argument("--dw-delta", action=argparse.BooleanOptionalAction, default=(name == "ftd"))
            s.add_argument("--epochs", type=int, default=18)
            s.add_argument("--bs", type=int, default=64)
            s.add_argument("--lr-lora", type=float, default=1e-3)
            s.add_argument("--lr-dense", type=float, default=2e-4)
            s.add_argument("--w-ce", type=float, default=0.5)
            s.add_argument("--w-kl", type=float, default=0.5)
            s.add_argument("--w-rel", type=float, default=3.0)
            s.add_argument("--w-cos", type=float, default=1.0)
            s.add_argument("--t-kd", type=float, default=2.0)
            s.add_argument("--ema", type=float, default=0.995)
            if name == "dual":
                s.add_argument("--fdv-epochs", type=int, default=18)
                s.add_argument("--mix-p", type=float, default=0.5)
    a = p.parse_args()
    t0 = time.perf_counter()
    print(f"[train_v6] {a.cmd} run={a.run} device={get_device()} (STRICTLY TEST-FREE & LEAK-FREE)", flush=True)
    {"ft": run_ft, "ftd": run_ftd, "dual": run_dual}[a.cmd](a)
    print(f"[train_v6] {a.run} finished in {(time.perf_counter()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
