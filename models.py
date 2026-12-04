"""Phase 1 (ZoobotMultiStageNet, 4.056M) + Phase 2 (Zoobot5FoldLoRANet, 4.746M <= 5M, Frozen Base + 33 Late 1x1 LoRA)."""

from __future__ import annotations

import copy
import math
from typing import Any

from config import BASE_ZOOBOT_PATH, MAX_INFERENCE_PARAMS, ZOOBOT_HF_REPO  # sets HF_HOME
from safetensors.torch import load_file as load_safetensors_torch
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

# Static 7x7 radial index masks centered at (3, 3):
#   r0: [2:5, 2:5] (9 cells)
#   r1: [1:6, 1:6] \ r0 (16 cells)
#   r2: outer border (24 cells)
_R0_IDX = [r * 7 + c for r in range(2, 5) for c in range(2, 5)]
_R1_IDX = [r * 7 + c for r in range(1, 6) for c in range(1, 6) if not (2 <= r < 5 and 2 <= c < 5)]
_R2_IDX = [r * 7 + c for r in range(7) for c in range(7) if not (1 <= r < 6 and 1 <= c < 6)]


def extract_spatial_from_maps(fm: torch.Tensor, b5: torch.Tensor) -> dict[str, torch.Tensor]:
    """Single-pass multi-stage spatial extraction from conv_head (B,1280,7,7) & blocks[5] (B,192,7,7)."""
    bsz, c_hd, h, w = fm.shape
    assert h == 7 and w == 7 and b5.shape[-2:] == (7, 7), f"Expected 7x7 feature maps, got {fm.shape} and {b5.shape}"
    fm_flat = fm.reshape(bsz, c_hd, 49)
    b5_flat = b5.reshape(bsz, b5.shape[1], 49)

    emb_final = fm_flat.mean(dim=-1)
    emb_ctr = fm_flat[:, :, _R0_IDX].mean(dim=-1)
    hd_r1_std = fm_flat[:, :, _R1_IDX].std(dim=-1, unbiased=False)
    fm_5x5 = fm[:, :, 1:6, 1:6]
    hd_a180_ch = (fm_5x5 - fm_5x5.flip(-2, -1)).abs().mean(dim=(-2, -1))

    b5_r1 = b5_flat[:, :, _R1_IDX].mean(dim=-1)
    b5_r1_std = b5_flat[:, :, _R1_IDX].std(dim=-1, unbiased=False)
    b5_r2_std = b5_flat[:, :, _R2_IDX].std(dim=-1, unbiased=False)
    return {
        "emb_final": emb_final,
        "emb_ctr": emb_ctr,
        "hd_r1_std": hd_r1_std,
        "hd_a180_ch": hd_a180_ch,
        "b5_r1": b5_r1,
        "b5_r1_std": b5_r1_std,
        "b5_r2_std": b5_r2_std,
    }


def _load_zoobot_backbone(pretrained: bool = True) -> nn.Module:
    if pretrained and BASE_ZOOBOT_PATH.is_file():
        bb = timm.create_model("efficientnet_b0", pretrained=False, num_classes=0)
        bb.load_state_dict(load_safetensors_torch(str(BASE_ZOOBOT_PATH), device="cpu"), strict=True)
        return bb
    if pretrained:
        return timm.create_model(f"hf_hub:{ZOOBOT_HF_REPO}", pretrained=True, num_classes=0)
    return timm.create_model("efficientnet_b0", pretrained=False, num_classes=0)


class ZoobotMultiStageNet(nn.Module):
    """Phase 1 single Zoobot EfficientNet-B0 wrapper (4,056,018 <= 5M) with blocks[5] + conv_head extraction."""

    def __init__(self, num_classes: int = 5, pretrained: bool = True) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.backbone = _load_zoobot_backbone(pretrained=pretrained)
        self.num_features: int = int(self.backbone.num_features)  # 1280
        self.head = nn.Linear(self.num_features, self.num_classes)

    def count_inference_elements(self) -> int:
        return sum(v.numel() for v in self.state_dict().values())

    def export_inference_state_dict(self) -> dict[str, torch.Tensor]:
        sd = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        n_el = sum(v.numel() for v in sd.values())
        if n_el > MAX_INFERENCE_PARAMS:
            raise RuntimeError(f"Compliance violation: {n_el:,} > {MAX_INFERENCE_PARAMS:,}")
        return sd

    def load_inference_state_dict(self, sd: dict[str, torch.Tensor]) -> None:
        n_el = sum(v.numel() for v in sd.values())
        if n_el > MAX_INFERENCE_PARAMS:
            raise RuntimeError(f"Compliance violation on load: {n_el:,} > {MAX_INFERENCE_PARAMS:,}")
        self.load_state_dict(sd, strict=True)

    def forward_multilayer(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        bb = self.backbone
        h = bb.bn1(bb.conv_stem(x))
        b5_out: torch.Tensor | None = None
        for idx, blk in enumerate(bb.blocks):
            h = blk(h)
            if idx == 5:
                b5_out = h
        fm = bb.bn2(bb.conv_head(h))
        assert b5_out is not None
        out = extract_spatial_from_maps(fm, b5_out)
        out["logits"] = self.head(out["emb_final"])
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_multilayer(x)["logits"]


class LoRAConv1x1(nn.Module):
    """Multi-fold rank-r parallel LoRA wrapper around a frozen 1x1 Conv2d (scale=0 -> exact frozen base)."""

    def __init__(self, base_conv: nn.Conv2d, num_folds: int = 5, rank: int = 4, alpha: float = 8.0) -> None:
        super().__init__()
        assert base_conv.kernel_size == (1, 1) and base_conv.groups == 1
        self.base = base_conv
        for p in self.base.parameters():
            p.requires_grad = False
        self.num_folds = int(num_folds)
        self.rank = int(rank)
        self.scaling = float(alpha) / float(rank)
        self.active_fold: int | None = None

        in_c, out_c = int(base_conv.in_channels), int(base_conv.out_channels)
        self.lora_A = nn.ParameterList()
        self.lora_B = nn.ParameterList()
        for _ in range(self.num_folds):
            wa = nn.Parameter(torch.empty(self.rank, in_c, 1, 1))
            nn.init.kaiming_uniform_(wa, a=math.sqrt(5.0))
            wb = nn.Parameter(torch.zeros(out_c, self.rank, 1, 1))
            self.lora_A.append(wa)
            self.lora_B.append(wb)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        f = self.active_fold
        if f is None:
            return out
        delta = F.conv2d(F.conv2d(x, self.lora_A[f]), self.lora_B[f])
        return out + self.scaling * delta


class Zoobot5FoldLoRANet(nn.Module):
    """Shared frozen Zoobot base (4,049,613) + 5 fold r=4 late-1x1 LoRA adapters & heads (696,345) = 4,745,958 <= 5M.

    CRITICAL INVARIANTS:
      - 100% of base weights frozen; ALL BatchNorm layers permanently in .eval() during both train and eval.
      - active_fold=None runs exact 0%-forgetting Frozen Base (Pass 0, 0 extra params).
      - active_fold=f (0..4) runs fold f adapter + head_f (global avg-pool readout).
    """

    def __init__(
        self,
        num_classes: int = 5,
        num_folds: int = 5,
        rank: int = 4,
        alpha: float = 8.0,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.num_folds = int(num_folds)
        self.rank = int(rank)
        self.alpha = float(alpha)

        self.backbone = _load_zoobot_backbone(pretrained=pretrained)
        for p in self.backbone.parameters():
            p.requires_grad = False

        # Wrap ONLY the 33 late 1x1 Conv2d layers in blocks.4..6 + conv_head
        self._lora_modules: list[LoRAConv1x1] = []
        targets: list[tuple[str, nn.Conv2d]] = []
        for name, mod in self.backbone.named_modules():
            if isinstance(mod, nn.Conv2d) and mod.kernel_size == (1, 1) and mod.groups == 1:
                if name.startswith(("blocks.4.", "blocks.5.", "blocks.6.", "conv_head")):
                    targets.append((name, mod))
        assert len(targets) == 33, f"Expected exactly 33 late 1x1 convs, found {len(targets)}"

        for name, mod in targets:
            wrapped = LoRAConv1x1(mod, num_folds=self.num_folds, rank=self.rank, alpha=self.alpha)
            parts = name.split(".")
            cur: Any = self.backbone
            for p in parts[:-1]:
                cur = cur[int(p)] if p.isdigit() else getattr(cur, p)
            last = parts[-1]
            if last.isdigit():
                cur[int(last)] = wrapped
            else:
                setattr(cur, last, wrapped)
            self._lora_modules.append(wrapped)

        self.num_features: int = int(self.backbone.num_features)  # 1280
        self.heads = nn.ModuleList([nn.Linear(self.num_features, self.num_classes) for _ in range(self.num_folds)])
        self._active_fold: int | None = None
        self._freeze_all_bn_eval()

    def _freeze_all_bn_eval(self) -> None:
        for m in self.backbone.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                m.eval()

    def train(self, mode: bool = True) -> "Zoobot5FoldLoRANet":
        super().train(mode)
        self._freeze_all_bn_eval()  # NEVER update base BN running stats!
        return self

    def set_active_fold(self, fold: int | None) -> None:
        self._active_fold = fold
        for lm in self._lora_modules:
            lm.active_fold = fold

    def get_fold_parameters(self, fold: int) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for lm in self._lora_modules:
            params.append(lm.lora_A[fold])
            params.append(lm.lora_B[fold])
        params.extend(self.heads[fold].parameters())
        return params

    def set_trainable_fold(self, fold: int) -> list[nn.Parameter]:
        for p in self.parameters():
            p.requires_grad = False
        fold_params = self.get_fold_parameters(fold)
        for p in fold_params:
            p.requires_grad = True
        self.set_active_fold(fold)
        return fold_params

    def get_fold_state_dict(self, fold: int) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for i, lm in enumerate(self._lora_modules):
            out[f"lora.{i}.A"] = lm.lora_A[fold].detach().cpu().clone()
            out[f"lora.{i}.B"] = lm.lora_B[fold].detach().cpu().clone()
        out["head.weight"] = self.heads[fold].weight.detach().cpu().clone()
        out["head.bias"] = self.heads[fold].bias.detach().cpu().clone()
        return out

    def load_fold_state_dict(self, fold: int, fsd: dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            for i, lm in enumerate(self._lora_modules):
                lm.lora_A[fold].copy_(fsd[f"lora.{i}.A"].to(lm.lora_A[fold].device))
                lm.lora_B[fold].copy_(fsd[f"lora.{i}.B"].to(lm.lora_B[fold].device))
            self.heads[fold].weight.copy_(fsd["head.weight"].to(self.heads[fold].weight.device))
            self.heads[fold].bias.copy_(fsd["head.bias"].to(self.heads[fold].bias.device))

    def count_inference_elements(self) -> int:
        return sum(v.numel() for v in self.state_dict().values())

    def export_inference_state_dict(self) -> dict[str, torch.Tensor]:
        sd = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        n_el = sum(v.numel() for v in sd.values())
        if n_el > MAX_INFERENCE_PARAMS:
            raise RuntimeError(f"Compliance violation: {n_el:,} > {MAX_INFERENCE_PARAMS:,}")
        return sd

    def load_inference_state_dict(self, sd: dict[str, torch.Tensor]) -> None:
        n_el = sum(v.numel() for v in sd.values())
        if n_el > MAX_INFERENCE_PARAMS:
            raise RuntimeError(f"Compliance violation on load: {n_el:,} > {MAX_INFERENCE_PARAMS:,}")
        self.load_state_dict(sd, strict=True)
        self._freeze_all_bn_eval()

    def forward_shared_prefix(self, x: torch.Tensor) -> torch.Tensor:
        """Frozen stem + blocks[0..3] — 100% identical across Pass 0 and all 5 folds!"""
        bb = self.backbone
        h = bb.bn1(bb.conv_stem(x))
        for idx in range(4):
            h = bb.blocks[idx](h)
        return h

    def forward_late_from_b3(self, h3: torch.Tensor, fold: int | None) -> dict[str, torch.Tensor]:
        """Run blocks[4..6] + conv_head from cached blocks[3] output for fold=None (Frozen) or fold=0..4."""
        self.set_active_fold(fold)
        bb = self.backbone
        h = bb.blocks[4](h3)
        b5_out = bb.blocks[5](h)
        h = bb.blocks[6](b5_out)
        fm = bb.bn2(bb.conv_head(h))
        out = extract_spatial_from_maps(fm, b5_out)
        if fold is not None:
            out["logits"] = self.heads[fold](out["emb_final"])
        return out

    def forward_multilayer(self, x: torch.Tensor, fold: int | None = None) -> dict[str, torch.Tensor]:
        f = self._active_fold if fold is None else fold
        return self.forward_late_from_b3(self.forward_shared_prefix(x), fold=f)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert self._active_fold is not None, "Call set_active_fold(f) before forward()."
        return self.forward_late_from_b3(self.forward_shared_prefix(x), fold=self._active_fold)["logits"]


class FoldLoRAEMA:
    """Lightweight EMA tracking ONLY the 139,269 trainable parameters of fold f."""

    def __init__(self, model: Zoobot5FoldLoRANet, fold: int, decay: float = 0.995) -> None:
        self.fold = int(fold)
        self.decay = float(decay)
        self.num_updates = 0
        self.shadow = {k: v.clone() for k, v in model.get_fold_state_dict(fold).items()}

    @torch.no_grad()
    def update(self, model: Zoobot5FoldLoRANet) -> None:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        cur = model.get_fold_state_dict(self.fold)
        for k, v in cur.items():
            self.shadow[k].lerp_(v, 1.0 - d)
