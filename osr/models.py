"""Backbone wrapper supporting LP-FT, LLRD, EMA, SupCon head, RoPE-safe ViPER, and multi-layer extraction (v3)."""

from __future__ import annotations

import copy
import re
from typing import Any

from osr.config import ModelSpec  # Sets local HF_HOME before timm/huggingface_hub import

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class GalaxyBackbone(nn.Module):
    """Unified timm wrapper with exact (emb_final, emb_mid, logits) extraction, SupCon head, and ViPER."""

    def __init__(
        self,
        spec: ModelSpec,
        num_classes: int = 5,
        pretrained: bool = True,
        supcon_dim: int = 128,
        frozen_extractor: bool = False,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.num_classes = int(num_classes)
        self.frozen_extractor = bool(frozen_extractor)

        kwargs: dict[str, Any] = dict(spec.timm_kwargs)
        if not frozen_extractor:
            kwargs["drop_path_rate"] = spec.drop_path_rate
        self.backbone = timm.create_model(
            spec.timm_name,
            pretrained=pretrained,
            num_classes=0 if frozen_extractor else self.num_classes,
            **kwargs,
        )
        self.num_features: int = int(self.backbone.num_features)

        if not frozen_extractor and supcon_dim > 0:
            self.supcon_proj = nn.Sequential(
                nn.Linear(self.num_features, self.num_features),
                nn.GELU(),
                nn.Linear(self.num_features, supcon_dim),
            )
        else:
            self.supcon_proj = None

    def _register_mid_hooks(self, captured: list[torch.Tensor]) -> list[Any]:
        """Attach lightweight forward hooks to extract uncollapsed intermediate features in a single pass."""
        handles: list[Any] = []
        m = self.backbone

        def _hook(_mod, _inp, out):
            t = out[0] if isinstance(out, (tuple, list)) else out
            captured.append(t)

        if hasattr(m, "blocks") and len(m.blocks) >= 4:
            # ViTs (DINOv2, EVA-02, SigLIP): average blocks[-4] and blocks[-3]
            handles.append(m.blocks[-4].register_forward_hook(_hook))
            handles.append(m.blocks[-3].register_forward_hook(_hook))
        elif hasattr(m, "stages") and len(m.stages) >= 2:
            # ConvNeXt-V2: penultimate stage (-2) feature map
            handles.append(m.stages[-2].register_forward_hook(_hook))
        elif hasattr(m, "layers") and len(m.layers) >= 2:
            # SwinV2 fallback: penultimate layer (-2)
            handles.append(m.layers[-2].register_forward_hook(_hook))
        return handles

    def _pool_mid_features(self, captured: list[torch.Tensor]) -> torch.Tensor:
        """Pool hooked intermediate tensors into a fixed (B, D_mid) embedding."""
        m = self.backbone
        if hasattr(m, "blocks") and len(captured) == 2:
            # Average blocks[-4] and blocks[-3] tokens: (B, N, D)
            h = 0.5 * (captured[0].float() + captured[1].float())
            n_pref = int(getattr(m, "num_prefix_tokens", 0))
            if n_pref > 0 and h.size(1) > n_pref:
                cls_tok = h[:, 0, :]
                patch_mean = h[:, n_pref:, :].mean(dim=1)
                return torch.cat([cls_tok, patch_mean], dim=-1)
            return h.mean(dim=1)

        h = captured[-1].float()
        if h.ndim == 4:
            # ConvNeXt NCHW or Swin NHWC
            if hasattr(m, "stages"):
                return h.mean(dim=(-2, -1))
            return h.mean(dim=(1, 2))
        if h.ndim == 3:
            return h.mean(dim=1)
        return h

    def forward_features_and_logits(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Single forward pass returning (emb_final, logits) where logits == emb_final @ W.T + b."""
        feats = self.backbone.forward_features(x)
        emb = self.backbone.forward_head(feats, pre_logits=True)
        if self.frozen_extractor:
            return emb, emb
        head = self.backbone.get_classifier()
        logits = head(emb)
        return emb, logits

    def forward_multilayer(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Single forward pass returning (emb_final, emb_mid, logits_or_None)."""
        captured: list[torch.Tensor] = []
        handles = self._register_mid_hooks(captured)
        try:
            feats = self.backbone.forward_features(x)
            emb_final = self.backbone.forward_head(feats, pre_logits=True)
            if self.frozen_extractor:
                logits = None
            else:
                logits = self.backbone.get_classifier()(emb_final)
            emb_mid = self._pool_mid_features(captured) if captured else emb_final
        finally:
            for h in handles:
                h.remove()
        return emb_final, emb_mid, logits

    def forward_supcon_proj(self, emb: torch.Tensor) -> torch.Tensor:
        assert self.supcon_proj is not None
        return F.normalize(self.supcon_proj(emb), dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, logits = self.forward_features_and_logits(x)
        return logits

    def forward_viper(self, x: torch.Tensor) -> torch.Tensor:
        """ViPER auxiliary forward for ViTs (DINOv2, SigLIP, and EVA-02 with 2D RoPE).

        Permutes spatial patch tokens immediately after patch_embed before positional encoding
        so each authentic telescope patch receives a random spatial position (both abs pos_embed
        and 2D RoPE) while [CLS]/register tokens stay anchored.
        """
        if not self.spec.is_vit:
            raise RuntimeError(f"ViPER is only supported for ViT backbones, got {self.spec.name}")

        m = self.backbone
        tokens = m.patch_embed(x)  # (B, H, W, D) if dynamic/nhwc or (B, N, D)

        if tokens.ndim == 4:
            bsz, h_p, w_p, dim = tokens.shape
            flat = tokens.reshape(bsz, h_p * w_p, dim)
            perm = torch.rand((bsz, h_p * w_p), device=tokens.device).argsort(dim=-1)
            shuffled = torch.gather(flat, dim=1, index=perm.unsqueeze(-1).expand(-1, -1, dim))
            tokens = shuffled.reshape(bsz, h_p, w_p, dim)
        else:
            bsz, n_p, dim = tokens.shape
            perm = torch.rand((bsz, n_p), device=tokens.device).argsort(dim=-1)
            tokens = torch.gather(tokens, dim=1, index=perm.unsqueeze(-1).expand(-1, -1, dim))

        # Pass through model's exact positional encoding + blocks + norm + head
        if hasattr(m, "rope") and m.rope is not None:
            # EVA-02 path (returns (tokens, rot_pos_embed))
            tokens, rot_pos_embed = m._pos_embed(tokens)
            tokens = m.norm_pre(tokens)
            if getattr(m, "rope_mixed", False) and rot_pos_embed is not None:
                for i, blk in enumerate(m.blocks):
                    tokens = blk(tokens, rope=rot_pos_embed[i])
            else:
                for blk in m.blocks:
                    tokens = blk(tokens, rope=rot_pos_embed)
            tokens = m.norm(tokens)
            return m.forward_head(tokens, pre_logits=False)

        # Standard timm ViT path (DINOv2, SigLIP)
        tokens = m._pos_embed(tokens)
        if hasattr(m, "patch_drop") and m.patch_drop is not None:
            tokens = m.patch_drop(tokens)
        if hasattr(m, "norm_pre") and m.norm_pre is not None:
            tokens = m.norm_pre(tokens)
        tokens = m.blocks(tokens)
        tokens = m.norm(tokens)
        return m.forward_head(tokens, pre_logits=False)

    def get_head_params(self) -> tuple[torch.Tensor, torch.Tensor]:
        head = self.backbone.get_classifier()
        return head.weight.detach().float().cpu(), head.bias.detach().float().cpu()

    def freeze_backbone(self) -> None:
        """Freeze all backbone weights except the linear classifier head (LP-FT Stage A)."""
        for p in self.backbone.parameters():
            p.requires_grad = False
        if self.supcon_proj is not None:
            for p in self.supcon_proj.parameters():
                p.requires_grad = False
        head = self.backbone.get_classifier()
        for p in head.parameters():
            p.requires_grad = True

    def unfreeze_all(self) -> None:
        """Unfreeze all parameters (LP-FT Stage B)."""
        for p in self.parameters():
            p.requires_grad = True

    def get_head_param_groups(self, lr: float, weight_decay: float) -> list[dict[str, Any]]:
        head = self.backbone.get_classifier()
        decay, no_decay = [], []
        for name, p in head.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim <= 1 or name.endswith(".bias") or name == "bias":
                no_decay.append(p)
            else:
                decay.append(p)
        groups = []
        if decay:
            groups.append({"params": decay, "lr": lr, "weight_decay": weight_decay})
        if no_decay:
            groups.append({"params": no_decay, "lr": lr, "weight_decay": 0.0})
        return groups

    def get_llrd_param_groups(
        self,
        base_lr: float,
        weight_decay: float,
        llrd: float,
    ) -> list[dict[str, Any]]:
        """Layer-wise Learning Rate Decay (LLRD) parameter groups for ViTs, EVA-02, ConvNeXt-V2, and SwinV2."""
        if self.spec.is_vit and hasattr(self.backbone, "blocks"):
            num_layers = len(self.backbone.blocks) + 1
            max_layer = num_layers

            def _layer_id(name: str) -> int:
                if any(name.startswith(k) for k in ("patch_embed", "pos_embed", "cls_token", "reg_token", "norm_pre", "rope")):
                    return 0
                m = re.match(r"blocks\.(\d+)\.", name)
                if m:
                    return int(m.group(1)) + 1
                return max_layer
        elif hasattr(self.backbone, "stages"):
            # ConvNeXtV2 (works for both Tiny [3,3,9,3] and Base [3,3,27,3])
            max_layer = 13
            s2_len = max(1, len(self.backbone.stages[2].blocks)) if len(self.backbone.stages) > 2 else 9

            def _layer_id(name: str) -> int:
                if name.startswith("stem"):
                    return 0
                m = re.match(r"stages\.(\d+)\.downsample", name)
                if m:
                    s = int(m.group(1))
                    return [1, 3, 5, 11][min(s, 3)]
                m = re.match(r"stages\.(\d+)\.blocks\.(\d+)\.", name)
                if m:
                    s, b = int(m.group(1)), int(m.group(2))
                    if s == 0:
                        return 1 + min(b, 2) // 2
                    if s == 1:
                        return 3 + min(b, 2) // 2
                    if s == 2:
                        return 5 + (b * 6) // s2_len
                    return 11 + min(b, 2) // 2
                return max_layer
        else:
            # SwinV2 fallback
            max_layer = 13

            def _layer_id(name: str) -> int:
                if name.startswith("patch_embed"):
                    return 0
                m = re.match(r"layers\.(\d+)\.", name)
                if m:
                    s = int(m.group(1))
                    return [2, 4, 8, 12][min(s, 3)]
                return max_layer

        buckets: dict[tuple[int, float], list[nn.Parameter]] = {}
        for name, p in self.backbone.named_parameters():
            if not p.requires_grad:
                continue
            lid = _layer_id(name)
            wd = (
                0.0
                if (
                    p.ndim <= 1
                    or name.endswith(".bias")
                    or "pos_embed" in name
                    or "cls_token" in name
                    or "reg_token" in name
                    or "gamma" in name
                )
                else weight_decay
            )
            buckets.setdefault((lid, wd), []).append(p)

        # Include auxiliary SupCon projection head at max_layer (full base_lr)
        if self.supcon_proj is not None:
            for name, p in self.supcon_proj.named_parameters():
                if not p.requires_grad:
                    continue
                wd = 0.0 if (p.ndim <= 1 or name.endswith(".bias")) else weight_decay
                buckets.setdefault((max_layer, wd), []).append(p)

        groups: list[dict[str, Any]] = []
        for (lid, wd), params in sorted(buckets.items()):
            scale = llrd ** (max_layer - lid)
            groups.append({"params": params, "lr": base_lr * scale, "weight_decay": wd})
        return groups


class ModelEMA:
    """Fast GPU Exponential Moving Average of model weights with step-warmup ramp."""

    def __init__(self, model: nn.Module, decay: float = 0.997) -> None:
        self.decay = float(decay)
        self.num_updates = 0
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        src = model._orig_mod if hasattr(model, "_orig_mod") else model
        for ema_p, model_p in zip(self.module.parameters(), src.parameters()):
            ema_p.lerp_(model_p.detach(), 1.0 - d)
        for ema_b, model_b in zip(self.module.buffers(), src.buffers()):
            ema_b.copy_(model_b)
