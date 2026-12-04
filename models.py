"""Compact timm wrappers (<=5M cap), 6-ch stem, multi-layer hooks, Sub-Center Cosine, discarded SupCon/NPOS heads, ViPER."""

from __future__ import annotations

import copy
import re
from typing import Any

from config import BackboneSpec, MAX_INFERENCE_PARAMS  # sets local HF_HOME

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class SubCenterCosineHead(nn.Module):
    """Sub-Center Cosine classifier capturing multi-modal sub-clusters per known galaxy class."""

    def __init__(self, in_features: int, num_classes: int, sub_centers: int = 3, scale: float = 16.0) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.num_classes = int(num_classes)
        self.sub_centers = int(sub_centers)
        self.scale = float(scale)
        self.weight = nn.Parameter(torch.empty(num_classes * sub_centers, in_features))
        nn.init.xavier_uniform_(self.weight)

    def cosine_similarities(self, emb: torch.Tensor) -> torch.Tensor:
        """Return (B, num_classes) max cosine similarity across each class's sub-centers."""
        x_n = F.normalize(emb.float(), dim=-1)
        w_n = F.normalize(self.weight.float(), dim=-1)
        cos_all = F.linear(x_n, w_n).view(-1, self.num_classes, self.sub_centers)
        return cos_all.max(dim=-1).values

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        return self.cosine_similarities(emb) * self.scale


class SupConLoss(nn.Module):
    """Supervised Contrastive Loss (Khosla et al., 2020) on L2-normalized auxiliary projections."""

    def __init__(self, temperature: float = 0.10) -> None:
        super().__init__()
        self.temperature = float(temperature)

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        z = F.normalize(features.float(), dim=-1)
        bsz = z.size(0)
        if bsz < 2:
            return z.new_zeros(())
        device = z.device
        lbl = labels.view(-1, 1)
        eye = torch.eye(bsz, device=device, dtype=torch.float32)
        pos_mask = torch.eq(lbl, lbl.T).float() * (1.0 - eye)
        sim = torch.matmul(z, z.T) / self.temperature
        sim = sim - sim.max(dim=1, keepdim=True).values.detach()
        exp_sim = torch.exp(sim) * (1.0 - eye)
        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True).clamp_min(1e-12))
        pos_counts = pos_mask.sum(dim=1)
        valid = pos_counts > 0
        if not torch.any(valid):
            return z.new_zeros(())
        return -((pos_mask * log_prob).sum(dim=1)[valid] / pos_counts[valid]).mean()


class VICRegLoss(nn.Module):
    """Variance-Covariance anti-collapse regularizer on embeddings (Bardes et al., ICLR 2022)."""

    def __init__(self, gamma: float = 1.0, var_weight: float = 1.0, cov_weight: float = 0.04) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.var_weight = float(var_weight)
        self.cov_weight = float(cov_weight)

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        x = emb.float()
        bsz, dim = x.shape
        if bsz < 4:
            return x.new_zeros(())
        x = x - x.mean(dim=0, keepdim=True)
        std = torch.sqrt(x.var(dim=0, unbiased=False) + 1e-4)
        var_loss = F.relu(self.gamma - std).mean()
        cov = (x.T @ x) / float(bsz - 1)
        off_diag = cov - torch.diag(torch.diag(cov))
        cov_loss = (off_diag * off_diag).sum() / float(dim)
        return self.var_weight * var_loss + self.cov_weight * cov_loss


class NPOSBoundarySynthesizer:
    """Non-Parametric Outlier Synthesis (Tao et al., ICLR 2023) in embedding space (training-only).

    Maintains a rolling per-class queue of normalized embeddings, identifies low-density boundary
    points via k-th nearest neighbor distance, and samples Gaussian virtual OOD points around them.
    """

    def __init__(self, num_classes: int, dim: int, queue_per_class: int = 256, k: int = 15, sigma: float = 0.08) -> None:
        self.num_classes = int(num_classes)
        self.dim = int(dim)
        self.cap = int(queue_per_class)
        self.k = int(k)
        self.sigma = float(sigma)
        self.queues: list[torch.Tensor] = [torch.empty((0, dim), dtype=torch.float32) for _ in range(num_classes)]

    @torch.no_grad()
    def update(self, emb: torch.Tensor, labels: torch.Tensor) -> None:
        z = F.normalize(emb.detach().float(), dim=-1).cpu()
        y = labels.detach().cpu()
        for c in range(self.num_classes):
            sub = z[y == c]
            if len(sub) == 0:
                continue
            q = torch.cat([self.queues[c], sub], dim=0)
            if len(q) > self.cap:
                q = q[-self.cap :]
            self.queues[c] = q

    @torch.no_grad()
    def sample_virtual_ood(self, n_samples: int, device: torch.device) -> torch.Tensor | None:
        min_ready = max(self.k + 2, 24)
        if any(len(q) < min_ready for q in self.queues):
            return None
        per_c = max(1, (n_samples + self.num_classes - 1) // self.num_classes)
        ood_list = []
        for c in range(self.num_classes):
            q = self.queues[c].to(device)  # (M, D) L2-normalized
            # Pairwise cosine distance
            dists = 1.0 - (q @ q.T)
            k_eff = min(self.k, len(q) - 1)
            kth = torch.topk(dists, k=k_eff + 1, dim=-1, largest=False).values[:, -1]
            # Pick boundary points (largest k-NN distance)
            n_b = min(max(per_c, 8), len(q))
            b_idx = torch.topk(kth, k=n_b, largest=True).indices
            anchors = q[b_idx]
            pick = anchors[torch.randint(0, len(anchors), (per_c,), device=device)]
            # Sample around boundary anchor and push slightly outward from class mean
            c_mean = F.normalize(q.mean(dim=0, keepdim=True), dim=-1)
            outward = F.normalize(pick - c_mean, dim=-1)
            synth = F.normalize(pick + self.sigma * torch.randn_like(pick) + 0.12 * outward, dim=-1)
            ood_list.append(synth)
        return torch.cat(ood_list, dim=0)[:n_samples]


def _adapt_stem_to_6ch(backbone: nn.Module) -> None:
    """Widen first 3-channel Conv2d stem to 6 channels with variance-preserving initialization (0.5 * W)."""
    for parent_name, module in backbone.named_modules():
        if isinstance(module, nn.Conv2d) and module.in_channels == 3:
            new_conv = nn.Conv2d(
                in_channels=6,
                out_channels=module.out_channels,
                kernel_size=module.kernel_size,
                stride=module.stride,
                padding=module.padding,
                dilation=module.dilation,
                groups=module.groups,
                bias=(module.bias is not None),
                padding_mode=module.padding_mode,
            )
            with torch.no_grad():
                w = module.weight.data
                new_conv.weight.data[:, :3] = 0.5 * w
                new_conv.weight.data[:, 3:] = 0.5 * w
                if module.bias is not None and new_conv.bias is not None:
                    new_conv.bias.data.copy_(module.bias.data)
            # Replace on parent module
            parts = parent_name.split(".")
            cur: Any = backbone
            for p in parts[:-1]:
                cur = cur[int(p)] if p.isdigit() else getattr(cur, p)
            last = parts[-1]
            if last.isdigit():
                cur[int(last)] = new_conv
            else:
                setattr(cur, last, new_conv)
            return
    raise RuntimeError("Could not locate 3-channel Conv2d stem to widen to 6 channels.")


class CompactGalaxyNet(nn.Module):
    """Compact <=5M galaxy classifier with multi-layer feature hooks and discarded training-only aux heads."""

    def __init__(
        self,
        spec: BackboneSpec,
        num_classes: int = 5,
        head_type: str = "subcenter_cosine",
        sub_centers: int = 3,
        cosine_scale: float = 16.0,
        pretrained: bool = True,
        with_aux_heads: bool = True,
        supcon_dim: int = 128,
        astro_dim: int = 40,
        with_physics_aux: bool = False,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.num_classes = int(num_classes)
        self.head_type = head_type

        kwargs: dict[str, Any] = dict(spec.timm_kwargs)
        if spec.drop_path_rate > 0:
            kwargs["drop_path_rate"] = spec.drop_path_rate
        self.backbone = timm.create_model(
            spec.timm_name,
            pretrained=pretrained,
            num_classes=0,  # Pure feature backbone; classifier head is self.head
            **kwargs,
        )
        if spec.in_chans == 6:
            _adapt_stem_to_6ch(self.backbone)
        elif spec.in_chans != 3:
            raise ValueError(f"Unsupported in_chans={spec.in_chans}")

        self.num_features: int = int(self.backbone.num_features)
        if head_type == "subcenter_cosine":
            self.head: nn.Module = SubCenterCosineHead(
                self.num_features, num_classes=self.num_classes, sub_centers=sub_centers, scale=cosine_scale
            )
        elif head_type == "linear":
            self.head = nn.Linear(self.num_features, self.num_classes)
        else:
            raise ValueError(f"Unknown head_type '{head_type}'")

        # Discarded training-only auxiliary heads (strictly excluded from inference .safetensors!)
        if with_aux_heads:
            self.aux_supcon: nn.Module | None = (
                nn.Sequential(
                    nn.Linear(self.num_features, self.num_features),
                    nn.GELU(),
                    nn.Linear(self.num_features, supcon_dim),
                )
                if supcon_dim > 0
                else None
            )
            self.aux_npos_head: nn.Module | None = nn.Linear(self.num_features, 1)
            self.aux_physics: nn.Module | None = (
                nn.Sequential(
                    nn.Linear(self.num_features, max(128, self.num_features // 2)),
                    nn.GELU(),
                    nn.Linear(max(128, self.num_features // 2), astro_dim),
                )
                if with_physics_aux
                else None
            )
        else:
            self.aux_supcon = None
            self.aux_npos_head = None
            self.aux_physics = None

    def count_inference_params(self) -> int:
        """Exact parameter count saved to inference .safetensors (backbone + head ONLY)."""
        return sum(p.numel() for p in self.backbone.parameters()) + sum(p.numel() for p in self.head.parameters())

    def export_inference_state_dict(self) -> dict[str, torch.Tensor]:
        """Return CPU state dict containing ONLY backbone.* and head.* (excludes aux_* heads)."""
        sd = {
            k: v.detach().cpu().contiguous()
            for k, v in self.state_dict().items()
            if not k.startswith("aux_")
        }
        n_params = sum(t.numel() for k, t in sd.items() if t.is_floating_point() or "num_batches" not in k)
        if n_params > MAX_INFERENCE_PARAMS:
            raise RuntimeError(f"Compliance violation: inference params {n_params:,} > {MAX_INFERENCE_PARAMS:,}")
        return sd

    def load_inference_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        bad_missing = [k for k in missing if not k.startswith("aux_")]
        if bad_missing or unexpected:
            raise RuntimeError(f"State dict mismatch: missing={bad_missing}, unexpected={unexpected}")

    def _register_mid_hooks(self, captured: list[torch.Tensor]) -> list[Any]:
        handles: list[Any] = []
        m = self.backbone

        def _hook(_mod, _inp, out):
            captured.append(out[0] if isinstance(out, (tuple, list)) else out)

        if hasattr(m, "stages") and len(m.stages) >= 2:
            handles.append(m.stages[-2].register_forward_hook(_hook))
        elif hasattr(m, "blocks") and len(m.blocks) >= 4:
            handles.append(m.blocks[-4].register_forward_hook(_hook))
            handles.append(m.blocks[-3].register_forward_hook(_hook))
        elif hasattr(m, "layers") and len(m.layers) >= 2:
            handles.append(m.layers[-2].register_forward_hook(_hook))
        return handles

    def _pool_mid(self, captured: list[torch.Tensor]) -> torch.Tensor:
        m = self.backbone
        if hasattr(m, "blocks") and len(captured) == 2:
            h = 0.5 * (captured[0].float() + captured[1].float())
            n_pref = int(getattr(m, "num_prefix_tokens", 0))
            if n_pref > 0 and h.size(1) > n_pref:
                return torch.cat([h[:, 0, :], h[:, n_pref:, :].mean(dim=1)], dim=-1)
            return h.mean(dim=1)
        h = captured[-1].float()
        if h.ndim == 4:
            return h.mean(dim=(-2, -1))
        if h.ndim == 3:
            return h.mean(dim=1)
        return h

    def forward_features_and_logits(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feats = self.backbone.forward_features(x)
        emb = self.backbone.forward_head(feats, pre_logits=True)
        logits = self.head(emb)
        return emb, logits

    def forward_multilayer(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single forward pass returning (emb_final, emb_mid, logits)."""
        captured: list[torch.Tensor] = []
        handles = self._register_mid_hooks(captured)
        try:
            feats = self.backbone.forward_features(x)
            emb_final = self.backbone.forward_head(feats, pre_logits=True)
            logits = self.head(emb_final)
            emb_mid = self._pool_mid(captured) if captured else emb_final
        finally:
            for h in handles:
                h.remove()
        return emb_final, emb_mid, logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, logits = self.forward_features_and_logits(x)
        return logits

    def forward_viper(self, x: torch.Tensor) -> torch.Tensor:
        """ViPER patch-token permutation for ViT and MobileViTv2 transformer blocks."""
        if not self.spec.is_vit:
            raise RuntimeError(f"ViPER only applies to ViT/MobileViT backbones, got {self.spec.name}")
        m = self.backbone

        # MobileViTv2 path: permute patch tokens along dim=-1 entering every MobileVitV2Block.transformer
        mvit_transformers = [
            mod.transformer
            for mod in m.modules()
            if mod.__class__.__name__ == "MobileVitV2Block" and hasattr(mod, "transformer")
        ]
        if mvit_transformers:
            handles = []

            def _perm_hook(_mod, inp):
                t = inp[0]  # (B, C, P, N)
                b, c, p, n_tok = t.shape
                perm = torch.rand((b, n_tok), device=t.device).argsort(dim=-1)
                idx = perm[:, None, None, :].expand(b, c, p, n_tok)
                return (torch.gather(t, dim=-1, index=idx),)

            for tr in mvit_transformers:
                handles.append(tr.register_forward_pre_hook(_perm_hook))
            try:
                _, logits = self.forward_features_and_logits(x)
                return logits
            finally:
                for h in handles:
                    h.remove()

        # Standard ViT path
        tokens = m.patch_embed(x)
        if tokens.ndim == 4:
            b, hp, wp, d = tokens.shape
            flat = tokens.reshape(b, hp * wp, d)
            perm = torch.rand((b, hp * wp), device=tokens.device).argsort(dim=-1)
            tokens = torch.gather(flat, 1, perm.unsqueeze(-1).expand(-1, -1, d)).reshape(b, hp, wp, d)
        else:
            b, np_, d = tokens.shape
            perm = torch.rand((b, np_), device=tokens.device).argsort(dim=-1)
            tokens = torch.gather(tokens, 1, perm.unsqueeze(-1).expand(-1, -1, d))
        tokens = m._pos_embed(tokens)
        if hasattr(m, "norm_pre") and m.norm_pre is not None:
            tokens = m.norm_pre(tokens)
        tokens = m.blocks(tokens)
        tokens = m.norm(tokens)
        emb = m.forward_head(tokens, pre_logits=True)
        return self.head(emb)

    def get_prototypes(self) -> np.ndarray | None:
        """Return L2-normalized class prototypes (K*S, D) if SubCenterCosineHead, else None."""
        if isinstance(self.head, SubCenterCosineHead):
            w = F.normalize(self.head.weight.detach().float(), dim=-1)
            return w.cpu().numpy().astype(np.float32)
        return None

    def freeze_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = False
        for p in self.head.parameters():
            p.requires_grad = True
        if self.aux_supcon is not None:
            for p in self.aux_supcon.parameters():
                p.requires_grad = False
        if self.aux_npos_head is not None:
            for p in self.aux_npos_head.parameters():
                p.requires_grad = False
        if self.aux_physics is not None:
            for p in self.aux_physics.parameters():
                p.requires_grad = False

    def unfreeze_all(self) -> None:
        for p in self.parameters():
            p.requires_grad = True

    def get_head_param_groups(self, lr: float, weight_decay: float) -> list[dict[str, Any]]:
        decay, no_decay = [], []
        for name, p in self.head.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim <= 1 or name.endswith(".bias"):
                no_decay.append(p)
            else:
                decay.append(p)
        groups = []
        if decay:
            groups.append({"params": decay, "lr": lr, "weight_decay": weight_decay})
        if no_decay:
            groups.append({"params": no_decay, "lr": lr, "weight_decay": 0.0})
        return groups

    def get_llrd_param_groups(self, base_lr: float, weight_decay: float, llrd: float) -> list[dict[str, Any]]:
        """Layer-wise LR decay for ConvNeXt-V2, MobileViTv2, and ViTs (including aux heads at max layer)."""
        if self.spec.is_vit and hasattr(self.backbone, "blocks"):
            max_layer = len(self.backbone.blocks) + 1

            def _lid(name: str) -> int:
                if any(name.startswith(k) for k in ("patch_embed", "pos_embed", "cls_token", "reg_token")):
                    return 0
                m = re.match(r"blocks\.(\d+)\.", name)
                return int(m.group(1)) + 1 if m else max_layer
        elif hasattr(self.backbone, "stages"):
            n_stages = len(self.backbone.stages)
            max_layer = 10

            def _lid(name: str) -> int:
                if name.startswith("stem"):
                    return 0
                m = re.match(r"stages\.(\d+)\.", name)
                if m:
                    s = int(m.group(1))
                    return min(max_layer - 1, 1 + int(round((s + 0.5) * (max_layer - 2) / max(n_stages, 1))))
                return max_layer
        else:
            max_layer = 8

            def _lid(name: str) -> int:
                return 0 if name.startswith("stem") else max_layer - 1

        buckets: dict[tuple[int, float], list[nn.Parameter]] = {}
        for name, p in self.backbone.named_parameters():
            if not p.requires_grad:
                continue
            lid = _lid(name)
            wd = 0.0 if (p.ndim <= 1 or name.endswith(".bias") or "gamma" in name) else weight_decay
            buckets.setdefault((lid, wd), []).append(p)

        for mod in (self.head, self.aux_supcon, self.aux_npos_head, self.aux_physics):
            if mod is None:
                continue
            for name, p in mod.named_parameters():
                if not p.requires_grad:
                    continue
                wd = 0.0 if (p.ndim <= 1 or name.endswith(".bias")) else weight_decay
                buckets.setdefault((max_layer, wd), []).append(p)

        groups = []
        for (lid, wd), params in sorted(buckets.items()):
            groups.append({"params": params, "lr": base_lr * (llrd ** (max_layer - lid)), "weight_decay": wd})
        return groups


class ModelEMA:
    """Fast GPU Exponential Moving Average of inference + training parameters."""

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
            ema_b.copy_(b)
