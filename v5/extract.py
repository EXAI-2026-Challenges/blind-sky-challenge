"""Deterministic fp32 8xD4 multi-view feature extraction (shared verbatim by train-bank fitting, evaluation & predict)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from v5.branch_net import MultiBranchZoobot
from v5.gpu_data import GpuImageBank, d4_views, eval_prep, seq_batches
from v5.teachers import teacher_embed

FEAT_KEYS: tuple[str, ...] = ("emb_final", "emb_ctr", "hd_r1_std", "hd_a180_ch", "b5_r1", "b5_r1_std", "b5_r2_std")
T_VIEW = "T"  # the base (champion FT) pass


def view_key(branch: str | None) -> str:
    return T_VIEW if branch is None else branch


class deterministic_fp32:
    def __init__(self, device: torch.device) -> None:
        self.device = device

    def __enter__(self) -> "deterministic_fp32":
        if self.device.type == "cuda":
            self.prev = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
                         torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic)
            torch.set_float32_matmul_precision("highest")
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
        return self

    def __exit__(self, *exc) -> None:
        if self.device.type == "cuda":
            torch.set_float32_matmul_precision("high")
            (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
             torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic) = self.prev


@torch.inference_mode()
def extract_multibranch(
    net: MultiBranchZoobot,
    bank: GpuImageBank,
    idx: np.ndarray,
    branches: list[str | None],
    batch_size: int = 64,
    use_d4: bool = True,
) -> dict[str, dict[str, np.ndarray]]:
    """Returns {view_key: {feat: (N, D) float32}}; logits only for views that have a head."""
    net.eval()
    dev = bank.device
    acc: dict[str, dict[str, list[np.ndarray]]] = {view_key(b): {} for b in branches}
    with deterministic_fp32(dev):
        for bi in seq_batches(idx, batch_size):
            x = eval_prep(bank.batch01(bi))
            views = d4_views(x) if use_d4 else [x]
            for b in branches:
                sums: dict[str, torch.Tensor] | None = None
                for v in views:
                    o = net.forward_multilayer(v, branch=b)
                    if sums is None:
                        sums = {k: t.float().clone() for k, t in o.items()}
                    else:
                        for k, t in o.items():
                            sums[k] += t.float()
                assert sums is not None
                dst = acc[view_key(b)]
                for k, t in sums.items():
                    dst.setdefault(k, []).append((t / float(len(views))).cpu().numpy())
    return {vk: {k: np.concatenate(v, 0).astype(np.float32) for k, v in d.items()} for vk, d in acc.items()}


@torch.inference_mode()
def extract_teacher(
    teacher: nn.Module, bank: GpuImageBank, idx: np.ndarray, batch_size: int = 64, n_views: int = 8
) -> dict[str, np.ndarray]:
    """Oracle diagnostic only (non-compliant >5M): fp16 autocast, mean over the first n_views D4 views."""
    dev = bank.device
    acc: dict[str, list[np.ndarray]] = {"emb_final": [], "emb_ctr": []}
    for bi in seq_batches(idx, batch_size):
        x = eval_prep(bank.batch01(bi))
        views = d4_views(x)[:n_views]
        sums: dict[str, torch.Tensor] | None = None
        for v in views:
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=(dev.type == "cuda")):
                o = teacher_embed(teacher, v)
            if sums is None:
                sums = {k: t.float().clone() for k, t in o.items()}
            else:
                for k, t in o.items():
                    sums[k] += t.float()
        assert sums is not None
        for k in acc:
            acc[k].append((sums[k] / float(len(views))).cpu().numpy())
    return {k: np.concatenate(v, 0).astype(np.float32) for k, v in acc.items()}
