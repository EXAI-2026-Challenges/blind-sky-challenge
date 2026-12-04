"""Compact <=5M galaxy students (Zoobot E0, ConvNeXt-V2-Femto) + training-only ConvNeXt-Nano teacher & L2-SP/KD helpers."""

from __future__ import annotations

import copy
import re
from typing import Any

from config import (
    BASE_FEMTO_PATH,
    BASE_MICRO_PATH,
    BASE_TEACHER_PATH,
    BASE_ZOOBOT_PATH,
    FEMTO_HF_REPO,
    MAX_INFERENCE_PARAMS,
    MICRO_HF_REPO,
    TEACHER_HF_REPO,
    ZOOBOT_HF_REPO,
)  # sets HF_HOME

from safetensors.torch import load_file as load_safetensors_torch
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

_TRAINING_ONLY_PREFIXES = ("aux_", "kd_proj_")


def _widen_stem_to_6ch(backbone: nn.Module) -> None:
    """Widen first 3-channel Conv2d stem to 6 channels with 0.5*W variance-preserving init."""
    for name, mod in backbone.named_modules():
        if isinstance(mod, nn.Conv2d) and mod.in_channels == 3:
            new_conv = nn.Conv2d(
                in_channels=6,
                out_channels=mod.out_channels,
                kernel_size=mod.kernel_size,
                stride=mod.stride,
                padding=mod.padding,
                dilation=mod.dilation,
                groups=mod.groups,
                bias=(mod.bias is not None),
                padding_mode=mod.padding_mode,
            )
            with torch.no_grad():
                w = mod.weight.data
                new_conv.weight.data[:, :3] = 0.5 * w
                new_conv.weight.data[:, 3:] = 0.5 * w
                if mod.bias is not None and new_conv.bias is not None:
                    new_conv.bias.data.copy_(mod.bias.data)
            parts = name.split(".")
            cur: Any = backbone
            for p in parts[:-1]:
                cur = cur[int(p)] if p.isdigit() else getattr(cur, p)
            last = parts[-1]
            if last.isdigit():
                cur[int(last)] = new_conv
            else:
                setattr(cur, last, new_conv)
            return
    raise RuntimeError("Could not locate 3-ch Conv2d stem to widen to 6 channels.")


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


class BaseCompactNet(nn.Module):
    """Unified wrapper for <=5M students (zoobot, femto, micro_6ch) and training-only teacher (zoobot_cnx_nano)."""

    def __init__(
        self,
        model_key: str,
        num_classes: int = 5,
        pretrained: bool = True,
        kd_teacher_dim: int = 0,
    ) -> None:
        super().__init__()
        self.model_key = model_key
        self.num_classes = int(num_classes)
        self.is_convnext = False

        if model_key == "zoobot":
            if pretrained and BASE_ZOOBOT_PATH.is_file():
                self.backbone = timm.create_model("efficientnet_b0", pretrained=False, num_classes=0)
                self.backbone.load_state_dict(load_safetensors_torch(str(BASE_ZOOBOT_PATH), device="cpu"), strict=True)
            elif pretrained:
                self.backbone = timm.create_model(f"hf_hub:{ZOOBOT_HF_REPO}", pretrained=True, num_classes=0)
            else:
                self.backbone = timm.create_model("efficientnet_b0", pretrained=False, num_classes=0)

        elif model_key == "femto":
            self.is_convnext = True
            if pretrained and BASE_FEMTO_PATH.is_file():
                self.backbone = timm.create_model("convnextv2_femto.fcmae_ft_in1k", pretrained=False, num_classes=0)
                self.backbone.load_state_dict(load_safetensors_torch(str(BASE_FEMTO_PATH), device="cpu"), strict=True)
            elif pretrained:
                self.backbone = timm.create_model(FEMTO_HF_REPO, pretrained=True, num_classes=0)
            else:
                self.backbone = timm.create_model("convnextv2_femto.fcmae_ft_in1k", pretrained=False, num_classes=0)

        elif model_key == "zoobot_cnx_nano":
            self.is_convnext = True
            if pretrained and BASE_TEACHER_PATH.is_file():
                self.backbone = timm.create_model("convnext_nano", pretrained=False, num_classes=0)
                self.backbone.load_state_dict(load_safetensors_torch(str(BASE_TEACHER_PATH), device="cpu"), strict=True)
            elif pretrained:
                self.backbone = timm.create_model(f"hf_hub:{TEACHER_HF_REPO}", pretrained=True, num_classes=0)
            else:
                self.backbone = timm.create_model("convnext_nano", pretrained=False, num_classes=0)

        elif model_key == "micro_6ch":
            if pretrained and BASE_MICRO_PATH.is_file():
                self.backbone = timm.create_model("mobilenetv2_050.lamb_in1k", pretrained=False, num_classes=0)
                self.backbone.load_state_dict(load_safetensors_torch(str(BASE_MICRO_PATH), device="cpu"), strict=True)
            elif pretrained:
                self.backbone = timm.create_model(MICRO_HF_REPO, pretrained=True, num_classes=0)
            else:
                self.backbone = timm.create_model("mobilenetv2_050.lamb_in1k", pretrained=False, num_classes=0)
            _widen_stem_to_6ch(self.backbone)
        else:
            raise ValueError(f"Unknown model_key '{model_key}'")

        self.num_features: int = int(self.backbone.num_features)
        self.head = nn.Linear(self.num_features, self.num_classes)

        # Training-only linear KD projectors (NEVER saved in inference .safetensors!)
        if kd_teacher_dim > 0:
            self.kd_proj_f: nn.Module | None = nn.Linear(self.num_features, int(kd_teacher_dim))
            self.kd_proj_c: nn.Module | None = nn.Linear(self.num_features, int(kd_teacher_dim))
        else:
            self.kd_proj_f = None
            self.kd_proj_c = None

    @staticmethod
    def _is_training_only_key(key: str) -> bool:
        return key.startswith(_TRAINING_ONLY_PREFIXES)

    def count_inference_elements(self) -> int:
        """Exact total tensor elements saved in .safetensors (backbone + head + ALL buffers; excludes training-only heads)."""
        return sum(v.numel() for k, v in self.state_dict().items() if not self._is_training_only_key(k))

    def export_inference_state_dict(self, allow_teacher: bool = False) -> dict[str, torch.Tensor]:
        sd = {
            k: v.detach().cpu().contiguous()
            for k, v in self.state_dict().items()
            if not self._is_training_only_key(k)
        }
        n_el = sum(v.numel() for v in sd.values())
        if (not allow_teacher) and n_el > MAX_INFERENCE_PARAMS:
            raise RuntimeError(f"Compliance violation: {self.model_key} elements {n_el:,} > {MAX_INFERENCE_PARAMS:,}")
        return sd

    def load_inference_state_dict(self, sd: dict[str, torch.Tensor]) -> None:
        missing, unexpected = self.load_state_dict(sd, strict=False)
        bad_missing = [k for k in missing if not self._is_training_only_key(k)]
        if bad_missing or unexpected:
            raise RuntimeError(f"State dict mismatch for {self.model_key}: missing={bad_missing}, unexpected={unexpected}")

    def _pool_map(self, feat_map: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.is_convnext:
            # Apply ConvNeXt head.norm (LayerNorm2d) on (B, C, 1, 1) -> matches backbone(x) to 0.00e+00!
            norm = self.backbone.head.norm
            emb_final = norm(feat_map.mean(dim=(-2, -1), keepdim=True)).flatten(1)
            emb_ctr = norm(_pool_center_crop_4d(feat_map)).flatten(1)
            return emb_final, emb_ctr
        emb_final = feat_map.mean(dim=(-2, -1))
        emb_ctr = _pool_center_crop_4d(feat_map).flatten(1)
        return emb_final, emb_ctr

    def forward_multilayer(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single forward pass returning (emb_final, emb_ctr, logits)."""
        feat_map = self.backbone.forward_features(x)
        emb_final, emb_ctr = self._pool_map(feat_map)
        logits = self.head(emb_final)
        return emb_final, emb_ctr, logits

    def forward_features_and_logits(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        emb_final, _, logits = self.forward_multilayer(x)
        return emb_final, logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, logits = self.forward_multilayer(x)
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
        for mod in (self.kd_proj_f, self.kd_proj_c):
            if mod is not None:
                for p in mod.parameters():
                    p.requires_grad = False

    def unfreeze_all(self) -> None:
        for p in self.parameters():
            p.requires_grad = True

    def get_llrd_param_groups(
        self,
        base_lr: float,
        weight_decay: float,
        llrd: float = 0.80,
        head_weight_decay: float | None = None,
    ) -> list[dict[str, Any]]:
        """Layer-wise LR decay for EfficientNet/MobileNet (10 buckets) and ConvNeXt/ConvNeXtV2 (7 buckets)."""
        h_wd = weight_decay if head_weight_decay is None else head_weight_decay

        if self.is_convnext:
            max_layer = 6

            def _lid(name: str) -> int:
                if name.startswith("stem"):
                    return 0
                m = re.match(r"stages\.(\d+)\.", name)
                if m:
                    return int(m.group(1)) + 1
                return 5
        else:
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

        for mod in (self.head, self.kd_proj_f, self.kd_proj_c):
            if mod is None:
                continue
            for name, p in mod.named_parameters():
                if not p.requires_grad:
                    continue
                wd = 0.0 if (p.ndim <= 1 or name.endswith(".bias")) else h_wd
                buckets.setdefault((max_layer, wd), []).append(p)

        return [
            {"params": params, "lr": base_lr * (llrd ** (max_layer - lid)), "weight_decay": wd}
            for (lid, wd), params in sorted(buckets.items())
        ]


class L2SPAnchor:
    """L2-SP regularization (Li et al., ICML 2018): 0.5 * lambda_sp * sum(||p - p0||_2^2) on backbone weights."""

    def __init__(self, backbone: nn.Module, lambda_sp: float) -> None:
        self.lambda_sp = float(lambda_sp)
        self.refs: list[tuple[nn.Parameter, torch.Tensor]] = []
        if self.lambda_sp > 0.0:
            for name, p in backbone.named_parameters():
                if p.requires_grad and p.ndim > 1 and not name.endswith(".bias"):
                    self.refs.append((p, p.detach().clone()))

    def loss(self) -> torch.Tensor:
        if not self.refs or self.lambda_sp <= 0.0:
            return torch.tensor(0.0)
        acc = self.refs[0][0].new_zeros((), dtype=torch.float32)
        for p, p0 in self.refs:
            diff = p.float() - p0.float()
            acc = acc + (diff * diff).sum()
        return 0.5 * self.lambda_sp * acc


def build_model(
    model_key: str,
    num_classes: int = 5,
    pretrained: bool = True,
    kd_teacher_dim: int = 0,
    with_aux_physics: bool = False,  # kept as ignored no-op kwarg for backward compatibility
) -> BaseCompactNet:
    _ = with_aux_physics
    return BaseCompactNet(
        model_key=model_key,
        num_classes=num_classes,
        pretrained=pretrained,
        kd_teacher_dim=kd_teacher_dim,
    )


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
