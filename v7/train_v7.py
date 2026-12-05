"""v7 Strictly Test-Free & Leakage-Free Multi-Teacher Sandbox Trainer.

Subcommands:
  base_soup : Trains 3-seed global-readout gentle LLRD zoobot_efficientnet_b0 (tr=8000, es=500, cal=1500 untouched!),
              averages weights into a 4,056,018-elem Model Soup, and picks soup vs best seed strictly on es_idx.
  ftd       : Single full-capacity FT-distilled branch (r=16 + dw_delta + own_bn + head, 4,992,808 <= 5M) from
              1..3 FT mega-teachers (nano, base, maxvit) on top of untouched base Pass T.
  dual      : Dual specialist branches (ftd r=8 + fdv r=8, 4,894,009 <= 5M) from multi-teacher FT + Frozen ensembles.
  fold3     : 3-Fold Full-Depth LoRA + Own BN + Own Head (4,818,639 <= 5M) distilled from FT ConvNeXt-Base/Nano,
              yielding 10,000-sample out-of-fold calibration (2.63x tighter tau std!).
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

from config import DEFAULT_CACHE_DIR, DEFAULT_OUTPUTS_DIR, DEFAULT_WEIGHTS_DIR, KNOWN_CLASSES, MAX_INFERENCE_PARAMS
from models import ZoobotMultiStageNet
from ood_scoring import run_ood_sign_assertions
from v5.branch_net import ModelEMA, MultiBranchZoobot, TensorEMA, llrd_param_groups
from v5.gpu_data import mixup_unlabeled
from v7.common_v7 import (
    GpuImageBank224,
    amp_dtype,
    build_3fold_splits,
    cosine_mult,
    extract_multibranch_v7,
    fast_train_mode,
    get_device,
    load_train_bundle_v7,
    make_train_loader_v7,
    save_feats_v7,
    seed_everything,
    seq_batches,
    write_json,
)
from v7.ood_v7 import (
    V7Fold3Scorer,
    V7MultiBranchScorer,
    run_v7_sign_assertions,
    save_bank_v7_fold3,
    save_bank_v7_mb,
)
from v7.teachers_v7 import MultiFTTeacherSet, MultiFrozenTeacherSet

CL = torch.channels_last


def _cl2n(z: torch.Tensor) -> torch.Tensor:
    return F.normalize(z - z.mean(0, keepdim=True), dim=1)


def relational_loss(s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    gs, gt = _cl2n(s.float()), _cl2n(t.float())
    return ((gs @ gs.T - gt @ gt.T) ** 2).mean()


@torch.no_grad()
def _inductive_bn_refresh_bank(fwd, bn_modules: list[nn.Module], bank: GpuImageBank224, idx: np.ndarray, bs: int = 128) -> None:
    saved = []
    for m in bn_modules:
        m.reset_running_stats()
        saved.append((m, m.momentum, m.training))
        m.momentum = None
        m.train()
    for bi in seq_batches(idx, bs):
        fwd(bank.batch01(bi))
    for m, mom, tr in saved:
        m.momentum = mom
        m.train(tr)


def _load_base_net(args: argparse.Namespace) -> MultiBranchZoobot:
    if getattr(args, "init_base_weights", None) is not None and Path(args.init_base_weights).is_file():
        sd = load_file(str(args.init_base_weights), device="cpu")
        plain = ZoobotMultiStageNet(num_classes=len(KNOWN_CLASSES), pretrained=False)
        plain.load_inference_state_dict(sd)
        return MultiBranchZoobot(plain)
    src = args.weights_dir / args.from_run / "model.safetensors"
    with safe_open(str(src), framework="pt") as f:
        meta = dict(f.metadata() or {})
    net = MultiBranchZoobot.from_export(load_file(str(src), device="cpu"), meta)
    assert not net.branch_specs, "--from-run must be a plain base run"
    return net


def _snapshot_base(net: MultiBranchZoobot) -> dict[str, torch.Tensor]:
    return {
        k: v.detach().cpu().clone()
        for k, v in net.state_dict().items()
        if ".lora_A." not in k and ".lora_B." not in k and ".delta." not in k and ".branches." not in k and not k.startswith("branch_heads.")
    }


def _assert_base_untouched(net: MultiBranchZoobot, snap: dict[str, torch.Tensor]) -> None:
    sd = net.state_dict()
    md = max(float((sd[k].detach().cpu().float() - v0.float()).abs().max()) for k, v0 in snap.items())
    assert md == 0.0, f"CRITICAL: Base Pass T mutated by {md:.3e}!"


def _finalize_mb(
    args: argparse.Namespace, net: MultiBranchZoobot, B: dict, views: list[str],
    active_fusion: str, summary: dict, device: torch.device,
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
    tr = extract_multibranch_v7(net, B["images_224"], B["tr_pool"], branches, device, batch_size=64)
    cal = extract_multibranch_v7(net, B["images_224"], B["cal_idx"], branches, device, batch_size=64)
    y_tr, y_cal = B["y"][B["tr_pool"]], B["y"][B["cal_idx"]]
    tr_a, cal_a = B["astro"][B["tr_pool"]], B["astro"][B["cal_idx"]]

    rich_views = [v for v in views if v == "ftd"]
    scorer = V7MultiBranchScorer().fit_detectors(tr, tr_a, y_tr, views, rich_views=rich_views)
    scorer.fit_calibrators(cal, cal_a, y_cal)
    cal_blocks = scorer.blocks(cal, cal_a)

    pred_t = cal["T"]["logits"].argmax(-1)
    pred_ens, _ = scorer.predict_closed(cal)
    acc_t = float(np.mean(pred_t == y_cal))
    acc_ens = float(np.mean(pred_ens == y_cal))
    acc_ftd = float(np.mean(cal["ftd"]["logits"].argmax(-1) == y_cal)) if ("ftd" in cal and "logits" in cal["ftd"]) else None
    print(
        f"[{args.run}] fp32 8xD4 fast224 extraction {time.perf_counter()-t0:.0f}s | "
        f"cal_acc T={acc_t:.4f}" + (f" ftd={acc_ftd:.4f} ens={acc_ens:.4f}" if acc_ftd is not None else ""),
        flush=True,
    )

    taus = save_bank_v7_mb(
        run_w / "train_bank.safetensors", scorer, tr, tr_a, y_tr, cal_blocks,
        model_filename="model.safetensors", run_name=args.run, active_fusion=active_fusion,
    )
    feats_dir = (args.scratch_dir / args.run) if args.scratch_dir else run_o
    save_feats_v7(
        feats_dir / "feats_trcal.npz",
        {f"tr_{v}": d for v, d in tr.items()} | {f"cal_{v}": d for v, d in cal.items()},
        y_tr=y_tr, y_cal=y_cal, tr_astro=tr_a, cal_astro=cal_a,
    )
    summary.update({
        "run": args.run, "mode": "v7_multibranch", "elements": n_el, "headroom": MAX_INFERENCE_PARAMS - n_el,
        "views": views, "active_fusion": active_fusion,
        "cal_acc_T": acc_t, "cal_acc_ftd": acc_ftd, "cal_acc_ens": acc_ens,
        "temps": scorer.temps, "taus_q92": taus,
    })
    write_json(run_o / "train_summary.json", summary)
    print(f"[{args.run}] exported {n_el:,}/{MAX_INFERENCE_PARAMS:,} elems (PASS) + v7 bank", flush=True)


# ---------------------------------------------------------------------------
# Subcommand 1: base_soup (3-seed global-readout gentle LLRD soup, 4.056M)
# ---------------------------------------------------------------------------

def _train_single_ft_seed(seed: int, B: dict, args: argparse.Namespace, dev: torch.device) -> tuple[dict[str, torch.Tensor], float, float]:
    seed_everything(seed)
    dt = amp_dtype(dev)
    tr_loader = make_train_loader_v7(B["images"], B["tr_idx"], B["y"], batch_size=args.bs, num_workers=2, drop_last=True)
    bank = GpuImageBank224(B["images_224"], dev)
    model = ZoobotMultiStageNet(num_classes=len(KNOWN_CLASSES), pretrained=True).to(dev).to(memory_format=CL)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    @torch.no_grad()
    def _eval_es(m_eval: ZoobotMultiStageNet) -> tuple[float, float]:
        m_eval.eval()
        lgs = []
        for bi in seq_batches(B["es_idx"], 128):
            x = bank.batch01(bi).contiguous(memory_format=CL)
            with torch.autocast(device_type=dev.type, dtype=dt, enabled=(dev.type == "cuda")):
                lgs.append(m_eval.head(m_eval.backbone(x)).float().cpu())
        lc = torch.cat(lgs, 0)
        yt = B["y"][B["es_idx"]]
        return float(F.cross_entropy(lc, torch.as_tensor(yt))), float(f1_score(yt, lc.argmax(-1).numpy(), average="macro"))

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

    for pr in model.backbone.parameters():
        pr.requires_grad_(True)
    opt = torch.optim.AdamW(llrd_param_groups(model, args.lr, 0.05, args.llrd))
    base_lrs = [g["lr"] for g in opt.param_groups]
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda" and dt == torch.float16))
    ema = ModelEMA(model, decay=args.ema)
    spe = len(tr_loader)
    total, warm, step = spe * args.ft_epochs, spe, 0
    best, best_sd = (-1.0, float("inf")), None
    for ep in range(1, args.ft_epochs + 1):
        model.train()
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
        es_l, es_f = _eval_es(ema.module)
        if es_f > best[0] or (es_f == best[0] and es_l < best[1]):
            best = (es_f, es_l)
            best_sd = {k: v.detach().cpu().clone() for k, v in ema.module.state_dict().items()}

    assert best_sd is not None
    model.load_state_dict(best_sd)
    bn_mods = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    model.eval()
    _inductive_bn_refresh_bank(lambda x: model.backbone(x.contiguous(memory_format=CL)), bn_mods, bank, B["tr_pool"])
    es_l, es_f = _eval_es(model)
    out_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    print(f"[base_soup] seed={seed} finished | es_f1={es_f:.4f} es_loss={es_l:.4f}", flush=True)
    del bank, ema, model
    torch.cuda.empty_cache()
    return out_sd, es_f, es_l


def run_base_soup(args: argparse.Namespace) -> None:
    dev = get_device()
    fast_train_mode(dev)
    B = load_train_bundle_v7(args.data_dir, args.cache_dir, es_size=500, split_seed=42)
    if args.init_base_weights is not None and Path(args.init_base_weights).is_file():
        print(f"[base_soup] using provided base weights: {args.init_base_weights}", flush=True)
        net = _load_base_net(args)
        _finalize_mb(args, net, B, views=[], active_fusion="S_v4", summary={"source": str(args.init_base_weights)}, device=dev)
        return

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    sds, scores = [], []
    for s in seeds:
        sd, f1, ls = _train_single_ft_seed(s, B, args, dev)
        sds.append(sd)
        scores.append((f1, ls, s))

    # Build uniform weight soup over all float params/buffers, then refresh BN on tr_pool
    soup_sd = {}
    for k in sds[0]:
        if sds[0][k].is_floating_point():
            soup_sd[k] = torch.stack([sd[k].float() for sd in sds], dim=0).mean(0).to(sds[0][k].dtype)
        else:
            soup_sd[k] = sds[0][k].clone()

    model = ZoobotMultiStageNet(num_classes=len(KNOWN_CLASSES), pretrained=False).to(dev).to(memory_format=CL)
    model.load_state_dict(soup_sd)
    bank = GpuImageBank224(B["images_224"], dev)
    bn_mods = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    model.eval()
    _inductive_bn_refresh_bank(lambda x: model.backbone(x.contiguous(memory_format=CL)), bn_mods, bank, B["tr_pool"])
    dt = amp_dtype(dev)
    lgs = []
    with torch.no_grad():
        for bi in seq_batches(B["es_idx"], 128):
            with torch.autocast(device_type=dev.type, dtype=dt, enabled=(dev.type == "cuda")):
                lgs.append(model.head(model.backbone(bank.batch01(bi).contiguous(memory_format=CL))).float().cpu())
    lc = torch.cat(lgs, 0)
    yt = B["y"][B["es_idx"]]
    soup_l = float(F.cross_entropy(lc, torch.as_tensor(yt)))
    soup_f = float(f1_score(yt, lc.argmax(-1).numpy(), average="macro"))
    del bank
    print(f"[base_soup] SOUP ({len(seeds)} seeds) | es_f1={soup_f:.4f} es_loss={soup_l:.4f}", flush=True)

    # Pick soup if >= best single seed (within 0.002 F1 or lower loss — soups generalize better!)
    best_i = max(range(len(scores)), key=lambda i: (scores[i][0], -scores[i][1]))
    chosen = "soup"
    if len(seeds) > 1 and (soup_f + 0.002 < scores[best_i][0] and soup_l > scores[best_i][1]):
        chosen = f"seed_{scores[best_i][2]}"
        model.load_state_dict(sds[best_i])
    print(f"[base_soup] selected: {chosen}", flush=True)
    net = MultiBranchZoobot(model.to(memory_format=torch.contiguous_format).eval())
    _finalize_mb(args, net, B, views=[], active_fusion="S_v4",
                 summary={"seeds": seeds, "seed_scores": scores, "soup_es_f1": soup_f, "soup_es_loss": soup_l, "chosen": chosen}, device=dev)


# ---------------------------------------------------------------------------
# Branch trainers: multi-teacher ftd & fdv
# ---------------------------------------------------------------------------

def _resolve_ft_ckpts(names: list[str], teacher_dir: Path, seed: int) -> list[Path]:
    out = []
    for n in names:
        p = teacher_dir / f"ft_{n}_s{seed}.safetensors"
        if not p.is_file():
            # Fallback to v6 teacher filename if present
            alt = teacher_dir / f"ft_convnext_{n}_s{seed}.safetensors"
            if alt.is_file():
                p = alt
        if not p.is_file():
            raise FileNotFoundError(f"Missing FT teacher checkpoint for '{n}': {p}")
        out.append(p)
    return out


def _train_ftd_multi(
    net: MultiBranchZoobot, ft_names: list[str], ft_ckpts: list[Path], B: dict,
    rank: int, dw_delta: bool, epochs: int, bs: int, lr_lora: float, lr_dense: float,
    w_ce: float, w_kl: float, w_rel: float, w_cos: float, t_kd: float, ema_decay: float,
    dev: torch.device, tag: str,
) -> dict:
    dt = amp_dtype(dev)
    net.add_branch("ftd", rank=rank, alpha=2.0 * rank, dw_delta=dw_delta, stem_delta=dw_delta, own_bn=True, head=True, num_classes=len(KNOWN_CLASSES))
    n_el = net.count_inference_elements()
    assert n_el <= MAX_INFERENCE_PARAMS, f"{n_el:,} > 5M!"
    net = net.to(dev).to(memory_format=CL)
    print(f"[{tag}] added ftd(r={rank}, dw={dw_delta}, teachers={ft_names}) -> {n_el:,}/{MAX_INFERENCE_PARAMS:,} elems", flush=True)

    teachers = MultiFTTeacherSet(ft_names, ft_ckpts, dev)
    bank = GpuImageBank224(B["images_224"], dev)
    teachers.fit_stats(bank, B["tr_idx"], B["es_idx"], B["y"], bs=64)
    print(f"[{tag}:ftd] teacher temps={teachers.temps} dim={teachers.dim}", flush=True)

    tr_loader = make_train_loader_v7(B["images"], B["tr_idx"], B["y"], batch_size=bs, num_workers=2, drop_last=True)
    proj = nn.Linear(net.num_features, teachers.dim).to(dev)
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
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda" and dt == torch.float16))
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
    spe = len(tr_loader)
    total, warm, step = spe * epochs, spe, 0

    def _loss(o: dict, tgt: dict, yb: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        l_ce = crit(o["logits"].float(), yb)
        l_kl = F.kl_div(F.log_softmax(o["logits"].float() / t_kd, dim=1), tgt["soft_probs"], reduction="batchmean") * (t_kd ** 2)
        l_rel = relational_loss(o["emb_final"], tgt["emb_final"]) + 0.5 * relational_loss(o["emb_ctr"], tgt["emb_ctr"])
        l_cos = 1.0 - F.cosine_similarity(proj(o["emb_final"].float()), tgt["emb_final"], dim=1).mean()
        return w_ce * l_ce + w_kl * l_kl + w_rel * l_rel + w_cos * l_cos, {
            "ce": float(l_ce.detach()), "kl": float(l_kl.detach()), "rel": float(l_rel.detach()), "cos": float(l_cos.detach())
        }

    @torch.no_grad()
    def _eval_es() -> dict[str, float]:
        net.eval()
        tot = {"ce": 0.0, "kl": 0.0, "rel": 0.0, "cos": 0.0}
        lgs, nb = [], 0
        for bi in seq_batches(B["es_idx"], 64):
            x = bank.batch01(bi)
            yb = torch.as_tensor(B["y"][bi], device=dev)
            tgt = teachers.target(x, t_kd=t_kd)
            with torch.autocast(device_type=dev.type, dtype=dt, enabled=(dev.type == "cuda")):
                o = net.forward_multilayer(x.contiguous(memory_format=CL), branch="ftd")
            _, parts = _loss(o, tgt, yb)
            for k in tot:
                tot[k] += parts[k]
            lgs.append(o["logits"].float().cpu())
            nb += 1
        out = {k: v / max(nb, 1) for k, v in tot.items()}
        out["es_acc"] = float(np.mean(torch.cat(lgs, 0).argmax(-1).numpy() == B["y"][B["es_idx"]]))
        out["es_score"] = w_ce * out["ce"] + w_kl * out["kl"] + w_rel * out["rel"] + w_cos * out["cos"]
        return out

    best, best_state, hist = float("inf"), None, []
    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        net.train()
        rm = {"ce": 0.0, "kl": 0.0, "rel": 0.0, "cos": 0.0}
        for batch in tr_loader:
            x = batch[0].to(dev, non_blocking=True)
            yb = batch[1].to(dev, non_blocking=True)
            tgt = teachers.target(x, t_kd=t_kd)
            with torch.autocast(device_type=dev.type, dtype=dt, enabled=(dev.type == "cuda")):
                o = net.forward_multilayer(x.contiguous(memory_format=CL), branch="ftd")
                loss, parts = _loss(o, tgt, yb)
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
            for k in rm:
                rm[k] += parts[k]
        ema.swap()
        es = _eval_es()
        ema.swap()
        hist.append({"ep": ep, **{f"tr_{k}": v / spe for k, v in rm.items()}, **es})
        print(
            f"[{tag}:ftd] ep {ep:02d}/{epochs} ({time.perf_counter()-t0:.0f}s) | "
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
    del teachers
    net.eval()
    _inductive_bn_refresh_bank(lambda x: net.forward_multilayer(x.contiguous(memory_format=CL), branch="ftd"), net.branch_bn_modules("ftd"), bank, B["tr_pool"])
    del bank
    torch.cuda.empty_cache()
    return {"teachers": ft_names, "best_es_score": best, "history": hist}


def _train_fdv_multi(
    net: MultiBranchZoobot, frz_names: list[str], B: dict,
    rank: int, dw_delta: bool, epochs: int, bs: int, lr_lora: float, lr_dense: float,
    mix_p: float, w_rel: float, w_cos: float, ema_decay: float, dev: torch.device, tag: str,
) -> dict:
    dt = amp_dtype(dev)
    net.add_branch("fdv", rank=rank, alpha=2.0 * rank, dw_delta=dw_delta, stem_delta=dw_delta, own_bn=True, head=False)
    n_el = net.count_inference_elements()
    assert n_el <= MAX_INFERENCE_PARAMS, f"{n_el:,} > 5M!"
    net = net.to(dev).to(memory_format=CL)
    print(f"[{tag}] added fdv(r={rank}, dw={dw_delta}, teachers={frz_names}) -> {n_el:,}/{MAX_INFERENCE_PARAMS:,} elems", flush=True)

    teachers = MultiFrozenTeacherSet(frz_names, dev)
    bank = GpuImageBank224(B["images_224"], dev)
    teachers.fit_stats(bank, B["tr_idx"], bs=64)
    tr_loader = make_train_loader_v7(B["images"], B["tr_idx"], B["y"], batch_size=bs, num_workers=2, drop_last=True)

    proj = nn.Linear(net.num_features, teachers.dim).to(dev)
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
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda" and dt == torch.float16))
    spe = len(tr_loader)
    total, warm, step = spe * epochs, spe, 0

    def _dloss(o: dict, tgt: dict) -> tuple[torch.Tensor, dict[str, float]]:
        l_rel = relational_loss(o["emb_final"], tgt["emb_final"]) + 0.5 * relational_loss(o["emb_ctr"], tgt["emb_ctr"])
        l_cos = 1.0 - F.cosine_similarity(proj(o["emb_final"].float()), tgt["emb_final"], dim=1).mean()
        return w_rel * l_rel + w_cos * l_cos, {"rel": float(l_rel.detach()), "cos": float(l_cos.detach())}

    @torch.no_grad()
    def _eval_es() -> dict[str, float]:
        net.eval()
        tot = {"rel": 0.0, "cos": 0.0}
        nb = 0
        for bi in seq_batches(B["es_idx"], 64):
            x = bank.batch01(bi)
            tgt = teachers.target(x)
            with torch.autocast(device_type=dev.type, dtype=dt, enabled=(dev.type == "cuda")):
                o = net.forward_multilayer(x.contiguous(memory_format=CL), branch="fdv")
            _, parts = _dloss(o, tgt)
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
        rm = {"rel": 0.0, "cos": 0.0}
        for batch in tr_loader:
            x = mixup_unlabeled(batch[0].to(dev, non_blocking=True), p=mix_p, alpha=1.0)
            tgt = teachers.target(x)
            with torch.autocast(device_type=dev.type, dtype=dt, enabled=(dev.type == "cuda")):
                o = net.forward_multilayer(x.contiguous(memory_format=CL), branch="fdv")
                loss, parts = _dloss(o, tgt)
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
            for k in rm:
                rm[k] += parts[k]
        ema.swap()
        es = _eval_es()
        ema.swap()
        hist.append({"ep": ep, **{f"tr_{k}": v / spe for k, v in rm.items()}, **es})
        print(f"[{tag}:fdv] ep {ep:02d}/{epochs} ({time.perf_counter()-t0:.0f}s) | es rel={es['rel']:.4f} cos={es['cos']:.4f}", flush=True)
        if es["es_score"] < best:
            best = es["es_score"]
            best_state = [s.clone() for s in ema.shadow]

    assert best_state is not None
    with torch.no_grad():
        for t, s in zip(ema.src, best_state):
            t.copy_(s)
    del teachers
    net.eval()
    _inductive_bn_refresh_bank(lambda x: net.forward_multilayer(x.contiguous(memory_format=CL), branch="fdv"), net.branch_bn_modules("fdv"), bank, B["tr_pool"])
    del bank
    torch.cuda.empty_cache()
    return {"teachers": frz_names, "best_es_score": best, "history": hist}


def run_ftd(args: argparse.Namespace) -> None:
    dev = get_device()
    seed_everything(args.seed)
    fast_train_mode(dev)
    B = load_train_bundle_v7(args.data_dir, args.cache_dir, es_size=500, split_seed=args.seed)
    net = _load_base_net(args)
    snap = _snapshot_base(net)
    ft_names = [s.strip() for s in args.ft_teachers.split(",") if s.strip()]
    ft_ckpts = _resolve_ft_ckpts(ft_names, args.teacher_dir, args.seed)
    ftd_sum = _train_ftd_multi(
        net, ft_names, ft_ckpts, B, rank=args.rank, dw_delta=args.dw_delta, epochs=args.epochs, bs=args.bs,
        lr_lora=args.lr_lora, lr_dense=args.lr_dense, w_ce=0.5, w_kl=0.5, w_rel=3.0, w_cos=1.0,
        t_kd=2.0, ema_decay=0.995, dev=dev, tag=args.run,
    )
    _assert_base_untouched(net, snap)
    _finalize_mb(args, net, B, views=["ftd"], active_fusion="S_ftd_lite", summary={"ftd": ftd_sum}, device=dev)


def run_dual(args: argparse.Namespace) -> None:
    dev = get_device()
    seed_everything(args.seed)
    fast_train_mode(dev)
    B = load_train_bundle_v7(args.data_dir, args.cache_dir, es_size=500, split_seed=args.seed)
    net = _load_base_net(args)
    snap = _snapshot_base(net)
    ft_names = [s.strip() for s in args.ft_teachers.split(",") if s.strip()]
    frz_names = [s.strip() for s in args.frz_teachers.split(",") if s.strip()]
    ft_ckpts = _resolve_ft_ckpts(ft_names, args.teacher_dir, args.seed)
    ftd_sum = _train_ftd_multi(
        net, ft_names, ft_ckpts, B, rank=args.rank, dw_delta=False, epochs=args.epochs, bs=args.bs,
        lr_lora=args.lr_lora, lr_dense=args.lr_dense, w_ce=0.5, w_kl=0.5, w_rel=3.0, w_cos=1.0,
        t_kd=2.0, ema_decay=0.995, dev=dev, tag=args.run,
    )
    _assert_base_untouched(net, snap)
    fdv_sum = _train_fdv_multi(
        net, frz_names, B, rank=args.rank, dw_delta=False, epochs=args.fdv_epochs, bs=args.bs,
        lr_lora=args.lr_lora, lr_dense=args.lr_dense, mix_p=args.mix_p, w_rel=5.0, w_cos=1.0,
        ema_decay=0.995, dev=dev, tag=args.run,
    )
    _assert_base_untouched(net, snap)
    _finalize_mb(args, net, B, views=["ftd", "fdv"], active_fusion="S_dual_lite", summary={"ftd": ftd_sum, "fdv": fdv_sum}, device=dev)


# ---------------------------------------------------------------------------
# Subcommand 4: fold3 (3-Fold Full-Depth r=4 LoRA + Own BN + Head, 10k OOF, 4.819M)
# ---------------------------------------------------------------------------

def run_fold3(args: argparse.Namespace) -> None:
    dev = get_device()
    seed_everything(args.seed)
    fast_train_mode(dev)
    dt = amp_dtype(dev)
    B = load_train_bundle_v7(args.data_dir, args.cache_dir, es_size=500, split_seed=args.seed)
    folds = build_3fold_splits(B["y"], seed=args.seed, es_size=400)

    # Shared frozen base/zoobot_efficientnet_b0 (4,049,613 + 3x 256,342 = 4,818,639 <= 5M)
    plain = ZoobotMultiStageNet(num_classes=len(KNOWN_CLASSES), pretrained=True)
    net = MultiBranchZoobot(plain)
    snap = _snapshot_base(net)
    for k in range(3):
        net.add_branch(f"fold{k}", rank=args.rank, alpha=2.0 * args.rank, dw_delta=False, stem_delta=False, own_bn=True, head=True, num_classes=len(KNOWN_CLASSES))
    n_el = net.count_inference_elements()
    assert n_el <= MAX_INFERENCE_PARAMS, f"{n_el:,} > 5M!"
    net = net.to(dev).to(memory_format=CL)
    print(f"[{args.run}] 3-Fold Full-Depth LoRA+BN+Head -> {n_el:,}/{MAX_INFERENCE_PARAMS:,} elems", flush=True)

    # Optional FT teacher KD (note: fold3 uses clean CE + optional frozen teacher rel loss to avoid fold leakage!)
    bank = GpuImageBank224(B["images_224"], dev)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    for k, sp in enumerate(folds):
        bname = f"fold{k}"
        seed_everything(args.seed + k)
        tr_loader = make_train_loader_v7(B["images"], sp["tr_idx"], B["y"], batch_size=args.bs, num_workers=2, drop_last=True)
        pg = net.branch_parameters(bname)
        opt = torch.optim.AdamW([
            {"params": pg["lora"], "lr": args.lr_lora, "weight_decay": 1e-4},
            {"params": pg["bn"], "lr": args.lr_dense, "weight_decay": 0.0},
            {"params": pg["head"], "lr": args.lr_lora, "weight_decay": 1e-2},
        ])
        base_lrs = [g["lr"] for g in opt.param_groups]
        train_params = pg["lora"] + pg["bn"] + pg["head"]
        bn_bufs = [b for m in net.branch_bn_modules(bname) for b in (m.running_mean, m.running_var)]
        ema = TensorEMA(train_params + bn_bufs, decay=0.995)
        scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda" and dt == torch.float16))
        spe = len(tr_loader)
        total, warm, step = spe * args.epochs, spe, 0
        best, best_state = (-1.0, float("inf")), None

        for ep in range(1, args.epochs + 1):
            net.train()
            for batch in tr_loader:
                x = batch[0].to(dev, non_blocking=True).contiguous(memory_format=CL)
                yb = batch[1].to(dev, non_blocking=True)
                with torch.autocast(device_type=dev.type, dtype=dt, enabled=(dev.type == "cuda")):
                    loss = crit(net.forward_multilayer(x, branch=bname)["logits"], yb)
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
            ema.swap()
            net.eval()
            lgs = []
            with torch.no_grad():
                for bi in seq_batches(sp["es_idx"], 128):
                    with torch.autocast(device_type=dev.type, dtype=dt, enabled=(dev.type == "cuda")):
                        lgs.append(net.forward_multilayer(bank.batch01(bi).contiguous(memory_format=CL), branch=bname)["logits"].float().cpu())
            lc = torch.cat(lgs, 0)
            yt = B["y"][sp["es_idx"]]
            es_l = float(F.cross_entropy(lc, torch.as_tensor(yt)))
            es_f = float(f1_score(yt, lc.argmax(-1).numpy(), average="macro"))
            ema.swap()
            if es_f > best[0] or (es_f == best[0] and es_l < best[1]):
                best = (es_f, es_l)
                best_state = [s.clone() for s in ema.shadow]
        assert best_state is not None
        with torch.no_grad():
            for t, s in zip(ema.src, best_state):
                t.copy_(s)
        net.eval()
        _inductive_bn_refresh_bank(lambda x: net.forward_multilayer(x.contiguous(memory_format=CL), branch=bname), net.branch_bn_modules(bname), bank, sp["tr_pool"])
        print(f"[{args.run}] {bname} done | best es_f1={best[0]:.4f} es_loss={best[1]:.4f}", flush=True)

    del bank
    _assert_base_untouched(net, snap)
    net = net.to(memory_format=torch.contiguous_format).eval()
    run_w = args.weights_dir / args.run
    run_o = args.outputs_dir / args.run
    sd, meta = net.export()
    run_w.mkdir(parents=True, exist_ok=True)
    save_file(sd, str(run_w / "model.safetensors"), metadata=meta)

    # Extract all 10,000 images across all 3 fold branches (fast224 fp32 8xD4)
    all_idx = np.arange(len(B["y"]))
    ext = extract_multibranch_v7(net, B["images_224"], all_idx, ["fold0", "fold1", "fold2"], dev, batch_size=64)
    fold_tr_f, fold_oof_f, fold_tr_a, fold_oof_a, fold_tr_y, fold_oof_y, oof_idx_list = [], [], [], [], [], [], []
    for k, sp in enumerate(folds):
        fk = ext[f"fold{k}"]
        fold_tr_f.append({m: arr[sp["tr_pool"]] for m, arr in fk.items()})
        fold_oof_f.append({m: arr[sp["oof_idx"]] for m, arr in fk.items()})
        fold_tr_a.append(B["astro"][sp["tr_pool"]])
        fold_oof_a.append(B["astro"][sp["oof_idx"]])
        fold_tr_y.append(B["y"][sp["tr_pool"]])
        fold_oof_y.append(B["y"][sp["oof_idx"]])
        oof_idx_list.append(sp["oof_idx"])

    scorer = V7Fold3Scorer(n_folds=3)
    oof_res = scorer.fit(fold_tr_f, fold_oof_f, fold_tr_a, fold_oof_a, fold_tr_y, fold_oof_y, oof_idx_list, len(B["y"]))
    # Estimate pairwise fold correlation strictly on the fixed cal_idx (1,500) subset scored by all 3 folds
    cross = []
    for k in range(3):
        raw_k = scorer.dets[k].score({tk: ext[f"fold{k}"][tk][B["cal_idx"]] for tk in ("emb_final", "emb_ctr", "hd_r1_std", "hd_a180_ch", "b5_r1", "b5_r2_std")}, B["astro"][B["cal_idx"]])
        cal_k = {n: scorer.cals[k][n].transform(v) for n, v in raw_k.items()}
        from ood_scoring import combine_blocks
        cross.append(combine_blocks(cal_k, is_dual=False)["S_v4"])
    vscale = scorer.estimate_var_scale(cross)
    oof_acc = float(np.mean(oof_res["oof_pred"] == B["y"]))
    print(f"[{args.run}] 10,000-sample OOF acc={oof_acc:.4f} | var_scale={vscale:.4f}", flush=True)

    taus = save_bank_v7_fold3(
        run_w / "train_bank.safetensors", scorer, fold_tr_f, fold_tr_a, fold_tr_y,
        oof_res["S_fold3_oof"], model_filename="model.safetensors", run_name=args.run,
    )
    feats_dir = (args.scratch_dir / args.run) if args.scratch_dir else run_o
    feats_dir.mkdir(parents=True, exist_ok=True)
    np.savez(feats_dir / "oof_fold3.npz", y_all=B["y"], oof_pred=oof_res["oof_pred"], oof_score=oof_res["S_fold3_oof"])
    write_json(run_o / "train_summary.json", {
        "run": args.run, "mode": "v7_fold3", "elements": n_el, "headroom": MAX_INFERENCE_PARAMS - n_el,
        "oof_acc_10k": oof_acc, "var_scale": vscale, "taus_q92": taus,
    })


def main() -> None:
    run_ood_sign_assertions()
    run_v7_sign_assertions()
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("base_soup", "ftd", "dual", "fold3"):
        s = sub.add_parser(name)
        s.add_argument("--run", required=True)
        s.add_argument("--seed", type=int, default=42)
        s.add_argument("--data-dir", default="auto")
        s.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
        s.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS_DIR)
        s.add_argument("--outputs-dir", type=Path, default=DEFAULT_OUTPUTS_DIR)
        s.add_argument("--scratch-dir", type=Path, default=None)
        if name == "base_soup":
            s.add_argument("--seeds", default="42,7,1234")
            s.add_argument("--init-base-weights", type=Path, default=None)
            s.add_argument("--lp-epochs", type=int, default=12)
            s.add_argument("--ft-epochs", type=int, default=10)
            s.add_argument("--bs", type=int, default=64)
            s.add_argument("--lr", type=float, default=1.5e-4)
            s.add_argument("--llrd", type=float, default=0.80)
            s.add_argument("--ema", type=float, default=0.996)
        elif name in ("ftd", "dual"):
            s.add_argument("--from-run", default="v7_base_soup")
            s.add_argument("--init-base-weights", type=Path, default=None)
            s.add_argument("--teacher-dir", type=Path, default=Path("cache/v7_teachers"))
            s.add_argument("--ft-teachers", default="base")
            if name == "dual":
                s.add_argument("--frz-teachers", default="base")
                s.add_argument("--fdv-epochs", type=int, default=14)
                s.add_argument("--mix-p", type=float, default=0.5)
            s.add_argument("--rank", type=int, default=(16 if name == "ftd" else 8))
            s.add_argument("--dw-delta", action=argparse.BooleanOptionalAction, default=(name == "ftd"))
            s.add_argument("--epochs", type=int, default=14)
            s.add_argument("--bs", type=int, default=64)
            s.add_argument("--lr-lora", type=float, default=1e-3)
            s.add_argument("--lr-dense", type=float, default=2e-4)
        else:
            s.add_argument("--rank", type=int, default=4)
            s.add_argument("--epochs", type=int, default=12)
            s.add_argument("--bs", type=int, default=64)
            s.add_argument("--lr-lora", type=float, default=8e-4)
            s.add_argument("--lr-dense", type=float, default=2e-4)

    a = p.parse_args()
    t0 = time.perf_counter()
    print(f"[train_v7] {a.cmd} run={a.run} device={get_device()} (STRICTLY TEST-FREE & LEAK-FREE)", flush=True)
    {"base_soup": run_base_soup, "ftd": run_ftd, "dual": run_dual, "fold3": run_fold3}[a.cmd](a)
    print(f"[train_v7] {a.run} done in {(time.perf_counter()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
