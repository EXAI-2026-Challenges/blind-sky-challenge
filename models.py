"""Plan B Model: Pure-timm ConvNeXt-V2-Femto (4,852,090 base + 1,925 head_5 = 4,854,015 <= 5,000,000, ZERO BatchNorm)."""

from __future__ import annotations

import copy
import re
from typing import Any

from config import BASE_GAL10_PATH, MAX_INFERENCE_PARAMS  # sets HF_HOME
from safetensors.torch import load_file as load_safetensors_torch
import timm
import torch
import torch.nn as nn


def _pool_center_crop_4d(feat_map: torch.Tensor) -> torch.Tensor:
    """Center spatial average pool preserving (B, C, 1, 1) for ConvNeXt LayerNorm2d compatibility."""
    h, w = feat_map.shape[-2], feat_map.shape[-1]
    if h == 7 and w == 7:
        return feat_map[:, :, 2:5, 2:5].mean(dim=(-2, -1), keepdim=True)
    if h == 8 and w == 8:
        return feat_map[:, :, 2:6, 2:6].mean(dim=(-2, -1), keepdim=True)
    r0, r1 = h // 4, h - h // 4
    c0, c1 = w // 4, w - w // 4
    return feat_map[:, :, r0:r1, c0:c1].mean(dim=(-2, -1), keepdim=True)


class Gal10FemtoNet(nn.Module):
    """Pure-timm convnextv2_femto (10-ch pretrained morphology head + 5-ch task head = 4,854,015 <= 5M)."""

    def __init__(self, num_classes: int = 5, load_base: bool = True) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.backbone = timm.create_model("convnextv2_femto", pretrained=False, num_classes=10)
        if load_base:
            if not BASE_GAL10_PATH.is_file():
                raise FileNotFoundError(f"Offline base checkpoint not found: {BASE_GAL10_PATH}")
            sd = load_safetensors_torch(str(BASE_GAL10_PATH), device="cpu")
            self.backbone.load_state_dict(sd, strict=True)
        self.num_features: int = int(self.backbone.num_features)  # 384
        self.head_5 = nn.Linear(self.num_features, self.num_classes)

    def count_inference_elements(self) -> int:
        return sum(v.numel() for v in self.state_dict().values())

    def export_inference_state_dict(self) -> dict[str, torch.Tensor]:
        sd = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        n_el = sum(v.numel() for v in sd.values())
        if n_el > MAX_INFERENCE_PARAMS:
            raise RuntimeError(f"Compliance violation: elements {n_el:,} > {MAX_INFERENCE_PARAMS:,}")
        return sd

    def load_inference_state_dict(self, sd: dict[str, torch.Tensor]) -> None:
        n_el = sum(v.numel() for v in sd.values())
        if n_el > MAX_INFERENCE_PARAMS:
            raise RuntimeError(f"Compliance violation on load: elements {n_el:,} > {MAX_INFERENCE_PARAMS:,}")
        self.load_state_dict(sd, strict=True)

    def forward_all(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single forward pass returning (emb_final [384], emb_ctr [384], logits_10 [10], logits_5 [5])."""
        feat_map = self.backbone.forward_features(x)
        emb_final = self.backbone.forward_head(feat_map, pre_logits=True)
        emb_ctr = self.backbone.head.norm(_pool_center_crop_4d(feat_map)).flatten(1)
        logits_10 = self.backbone.head.fc(emb_final)
        logits_5 = self.head_5(emb_final)
        return emb_final, emb_ctr, logits_10, logits_5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, _, logits_5 = self.forward_all(x)
        return logits_5

    def get_llrd_param_groups(self, base_lr: float, weight_decay: float, llrd: float = 0.80) -> list[dict[str, Any]]:
        """Layer-wise LR decay: stem=0, stages.0..3=1..4, head.norm/head.fc=5, head_5=6."""
        max_layer = 6

        def _lid(name: str) -> int:
            if name.startswith("stem"):
                return 0
            m = re.match(r"stages\.(\d+)\.", name)
            if m:
                return int(m.group(1)) + 1
            return 5

        buckets: dict[tuple[int, float], list[nn.Parameter]] = {}
        for name, p in self.backbone.named_parameters():
            if not p.requires_grad:
                continue
            lid = _lid(name)
            wd = 0.0 if (p.ndim <= 1 or name.endswith(".bias")) else weight_decay
            buckets.setdefault((lid, wd), []).append(p)

        for name, p in self.head_5.named_parameters():
            if not p.requires_grad:
                continue
            wd = 0.0 if (p.ndim <= 1 or name.endswith(".bias")) else weight_decay
            buckets.setdefault((max_layer, wd), []).append(p)

        return [
            {"params": params, "lr": base_lr * (llrd ** (max_layer - lid)), "weight_decay": wd}
            for (lid, wd), params in sorted(buckets.items())
        ]


class L2SPMeanAnchor:
    """Anchors backbone parameters toward initial theta_0 via lambda_sp * mean((p - p0)^2)."""

    def __init__(self, backbone: nn.Module, lambda_sp: float) -> None:
        self.lambda_sp = float(lambda_sp)
        self.refs: list[tuple[nn.Parameter, torch.Tensor]] = []
        self.total_elems = 0
        if self.lambda_sp > 0.0:
            for p in backbone.parameters():
                if p.requires_grad:
                    self.refs.append((p, p.detach().clone()))
                    self.total_elems += p.numel()

    def loss(self) -> torch.Tensor:
        if not self.refs or self.lambda_sp <= 0.0:
            return torch.tensor(0.0)
        sq = self.refs[0][0].new_zeros((), dtype=torch.float32)
        for p, p0 in self.refs:
            d = p.float() - p0.float()
            sq = sq + (d * d).sum()
        return self.lambda_sp * (sq / float(max(1, self.total_elems)))


class ModelEMA:
    """Fast GPU Exponential Moving Average of model weights & buffers."""

    def __init__(self, model: nn.Module, decay: float = 0.996) -> None:
        self.decay = float(decay)
        self.num_updates = 0
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        for ema_p, p in zip(self.module.parameters(), model.parameters()):
            ema_p.lerp_(p.detach(), 1.0 - d)
        for ema_b, b in zip(self.module.buffers(), model.buffers()):
            if ema_b.is_floating_point():
                ema_b.lerp_(b.detach(), 1.0 - d)
            else:
                ema_b.copy_(b)
