"""Zoobot EfficientNet-B0 with Spatial Feature-Space Sky Subtraction (4,056,018 <= 5,000,000 elements)."""

from __future__ import annotations

import copy
import re
from typing import Any

from config import BASE_ZOOBOT_PATH, MAX_INFERENCE_PARAMS, ZOOBOT_HF_REPO  # sets HF_HOME
from safetensors.torch import load_file as load_safetensors_torch
import timm
import torch
import torch.nn as nn


def _pool_spatial_regions(feat_map: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass spatial decomposition of (B, C, H, W) into (emb_final, emb_ctr, emb_diff=emb_ctr-emb_outer)."""
    h, w = feat_map.shape[-2], feat_map.shape[-1]
    tot_cells = h * w
    tot_sum = feat_map.sum(dim=(-2, -1))
    emb_final = tot_sum / float(tot_cells)

    if h == 7 and w == 7:
        r0, r1, c0, c1 = 2, 5, 2, 5
    elif h == 8 and w == 8:
        r0, r1, c0, c1 = 2, 6, 2, 6
    else:
        r0, r1 = h // 4, h - h // 4
        c0, c1 = w // 4, w - w // 4

    ctr_patch = feat_map[:, :, r0:r1, c0:c1]
    ctr_cells = (r1 - r0) * (c1 - c0)
    ctr_sum = ctr_patch.sum(dim=(-2, -1))
    emb_ctr = ctr_sum / float(ctr_cells)
    emb_outer = (tot_sum - ctr_sum) / float(max(1, tot_cells - ctr_cells))
    emb_diff = emb_ctr - emb_outer
    return emb_final, emb_ctr, emb_diff


class ZoobotSpatialNet(nn.Module):
    """Zoobot EfficientNet-B0 (4,049,613 backbone + 6,405 linear head = 4,056,018 <= 5,000,000)."""

    def __init__(self, num_classes: int = 5, pretrained: bool = True, readout: str = "ctr_blend") -> None:
        super().__init__()
        if readout not in ("ctr_blend", "global"):
            raise ValueError(f"Unknown readout '{readout}'")
        self.num_classes = int(num_classes)
        self.readout = readout

        if pretrained and BASE_ZOOBOT_PATH.is_file():
            self.backbone = timm.create_model("efficientnet_b0", pretrained=False, num_classes=0)
            sd = load_safetensors_torch(str(BASE_ZOOBOT_PATH), device="cpu")
            self.backbone.load_state_dict(sd, strict=True)
        elif pretrained:
            self.backbone = timm.create_model(f"hf_hub:{ZOOBOT_HF_REPO}", pretrained=True, num_classes=0)
        else:
            self.backbone = timm.create_model("efficientnet_b0", pretrained=False, num_classes=0)

        self.num_features: int = int(self.backbone.num_features)  # 1280
        self.head = nn.Linear(self.num_features, self.num_classes)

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

    def forward_spatial(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single forward pass returning (emb_final [1280], emb_ctr [1280], emb_diff [1280], logits [5])."""
        feat_map = self.backbone.forward_features(x)
        emb_final, emb_ctr, emb_diff = _pool_spatial_regions(feat_map)
        rep = (0.5 * emb_final + 0.5 * emb_ctr) if self.readout == "ctr_blend" else emb_final
        logits = self.head(rep)
        return emb_final, emb_ctr, emb_diff, logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, _, logits = self.forward_spatial(x)
        return logits

    def set_bn_eval(self) -> list[nn.Module]:
        bns = []
        for m in self.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm) and m.training:
                m.eval()
                bns.append(m)
        return bns

    @staticmethod
    def restore_bn_train(bns: list[nn.Module]) -> None:
        for m in bns:
            m.train()

    def freeze_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = False
        for p in self.head.parameters():
            p.requires_grad = True

    def unfreeze_all(self) -> None:
        for p in self.parameters():
            p.requires_grad = True

    def get_llrd_param_groups(self, base_lr: float, weight_decay: float, llrd: float = 0.80) -> list[dict[str, Any]]:
        """Layer-wise LR decay: stem=0, blocks.0..6=1..7, conv_head=8, head=9."""
        max_layer = 9

        def _lid(name: str) -> int:
            if name.startswith("conv_stem") or name.startswith("bn1"):
                return 0
            m = re.match(r"blocks\.(\d+)\.", name)
            if m:
                return int(m.group(1)) + 1
            return 8

        buckets: dict[tuple[int, float], list[nn.Parameter]] = {}
        for name, p in self.backbone.named_parameters():
            if not p.requires_grad:
                continue
            lid = _lid(name)
            wd = 0.0 if (p.ndim <= 1 or name.endswith(".bias")) else weight_decay
            buckets.setdefault((lid, wd), []).append(p)

        for name, p in self.head.named_parameters():
            if not p.requires_grad:
                continue
            wd = 0.0 if (p.ndim <= 1 or name.endswith(".bias")) else weight_decay
            buckets.setdefault((max_layer, wd), []).append(p)

        return [
            {"params": params, "lr": base_lr * (llrd ** (max_layer - lid)), "weight_decay": wd}
            for (lid, wd), params in sorted(buckets.items())
        ]


class ModelEMA:
    """Fast GPU Exponential Moving Average with synchronized floating-point BN buffers."""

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
