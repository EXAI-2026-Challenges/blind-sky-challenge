"""GPU-resident image bank + GPU augmentation (Kaggle boxes only have 4 CPU cores; albumentations would bottleneck).

Train aug == champion recipe expressed as ONE per-sample affine grid:
  D4 (rot90 k + h/v flips) always, plus with p=0.85: rotate U(-180,180), scale U(0.95,1.05), shift U(-4%,+4%),
  bicubic sampling, REFLECTION padding (never constant fill), 256 -> 224 resize folded into the grid.
Eval prep: bicubic 256 -> 224 (same kernel as train), clamp to [0, 1] ("224_unit", mean=0, std=1).
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

IMG_OUT = 224


class GpuImageBank:
    """Holds a uint8 (N, 256, 256, 3) array on device; returns float [0,1] NCHW batches."""

    def __init__(self, images_u8: np.ndarray, device: torch.device) -> None:
        self.n = int(len(images_u8))
        self.device = device
        self.data = torch.from_numpy(np.ascontiguousarray(images_u8)).to(device)

    def batch01(self, idx: np.ndarray | torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(idx):
            idx = torch.as_tensor(np.asarray(idx, dtype=np.int64))
        x = self.data.index_select(0, idx.to(self.device))
        return x.permute(0, 3, 1, 2).float().div_(255.0).contiguous()


def eval_prep(x01: torch.Tensor, out: int = IMG_OUT) -> torch.Tensor:
    if x01.shape[-1] == out and x01.shape[-2] == out:
        return x01
    return F.interpolate(x01, size=(out, out), mode="bicubic", align_corners=False).clamp_(0.0, 1.0)


def _rand_affine_theta(b: int, device: torch.device, p_affine: float, scale: tuple[float, float], shift: float) -> torch.Tensor:
    k = torch.randint(0, 4, (b,), device=device).float() * (math.pi / 2.0)
    hf = torch.where(torch.rand(b, device=device) < 0.5, -1.0, 1.0)
    vf = torch.where(torch.rand(b, device=device) < 0.5, -1.0, 1.0)
    use = (torch.rand(b, device=device) < p_affine).float()
    ang = k + use * (torch.rand(b, device=device) * 2.0 - 1.0) * math.pi
    s = 1.0 + use * (torch.rand(b, device=device) * (scale[1] - scale[0]) + (scale[0] - 1.0))
    tx = use * (torch.rand(b, device=device) * 2.0 - 1.0) * (2.0 * shift)
    ty = use * (torch.rand(b, device=device) * 2.0 - 1.0) * (2.0 * shift)
    c, sn = torch.cos(ang) / s, torch.sin(ang) / s
    theta = torch.zeros(b, 2, 3, device=device)
    # input_coord = R(ang)/s @ diag(hf, vf) @ out_coord + t
    theta[:, 0, 0] = c * hf
    theta[:, 0, 1] = -sn * vf
    theta[:, 1, 0] = sn * hf
    theta[:, 1, 1] = c * vf
    theta[:, 0, 2] = tx
    theta[:, 1, 2] = ty
    return theta


def train_aug(
    x01: torch.Tensor,
    out: int = IMG_OUT,
    p_affine: float = 0.85,
    scale: tuple[float, float] = (0.95, 1.05),
    shift: float = 0.04,
) -> torch.Tensor:
    b = x01.shape[0]
    theta = _rand_affine_theta(b, x01.device, p_affine, scale, shift)
    grid = F.affine_grid(theta, size=(b, x01.shape[1], out, out), align_corners=False)
    y = F.grid_sample(x01, grid, mode="bicubic", padding_mode="reflection", align_corners=False)
    return y.clamp_(0.0, 1.0)


def mixup_unlabeled(x: torch.Tensor, p: float, alpha: float = 1.0) -> torch.Tensor:
    """Label-free pixel mixup on a random fraction p of the batch (support expansion for feature distillation ONLY)."""
    if p <= 0.0:
        return x
    b = x.shape[0]
    sel = torch.rand(b, device=x.device) < p
    if not bool(sel.any()):
        return x
    lam = torch.distributions.Beta(alpha, alpha).sample((b,)).to(x.device)
    lam = torch.maximum(lam, 1.0 - lam).view(b, 1, 1, 1)  # dominant image keeps >= 50%
    perm = torch.randperm(b, device=x.device)
    mixed = lam * x + (1.0 - lam) * x[perm]
    return torch.where(sel.view(b, 1, 1, 1), mixed, x)


def paired_mix(x1: torch.Tensor, x2: torch.Tensor, p: float, alpha: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Label-free mixup applied IDENTICALLY (same partner + lambda) to two augmented views of one batch,
    so the pair stays a valid positive pair for a self-supervised objective."""
    if p <= 0.0:
        return x1, x2
    b = x1.shape[0]
    sel = (torch.rand(b, device=x1.device) < p).view(b, 1, 1, 1)
    lam = torch.distributions.Beta(alpha, alpha).sample((b,)).to(x1.device)
    lam = torch.maximum(lam, 1.0 - lam).view(b, 1, 1, 1)
    perm = torch.randperm(b, device=x1.device)
    m1 = torch.where(sel, lam * x1 + (1.0 - lam) * x1[perm], x1)
    m2 = torch.where(sel, lam * x2 + (1.0 - lam) * x2[perm], x2)
    return m1, m2


def d4_views(x: torch.Tensor) -> list[torch.Tensor]:
    views: list[torch.Tensor] = []
    for k in range(4):
        r = torch.rot90(x, k=k, dims=(-2, -1))
        views.append(r)
        views.append(torch.flip(r, dims=(-1,)))
    return views


def epoch_batches(idx: np.ndarray, batch_size: int, rng: np.random.Generator, drop_last: bool = True) -> list[np.ndarray]:
    perm = rng.permutation(np.asarray(idx, dtype=np.int64))
    n_full = len(perm) // batch_size
    out = [perm[i * batch_size:(i + 1) * batch_size] for i in range(n_full)]
    if not drop_last and len(perm) % batch_size:
        out.append(perm[n_full * batch_size:])
    return out


def seq_batches(idx: np.ndarray, batch_size: int) -> list[np.ndarray]:
    idx = np.asarray(idx, dtype=np.int64)
    return [idx[i:i + batch_size] for i in range(0, len(idx), batch_size)]
