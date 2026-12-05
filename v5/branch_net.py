"""Multi-branch Zoobot-E0: the champion full-FT weights stay frozen as the base pass (exact, bit-identical),
plus named adapter branches sharing those weights.

A branch owns:
  - rank-r LoRA on ALL 64 1x1 convs (pointwise expand/project, SE reduce/expand, conv_head): 41,464 elems per rank
  - optional full depthwise-kernel deltas (182,016) and stem-conv delta (864)
  - its OWN BatchNorm set (affine + running stats, 84,081 elems) -> fixes the frozen-BN cap of zoobot_5fold_lora
  - optional head

Budget on top of the 4,056,018-elem FT base: r=12 -> 4,820,547 | r=16 -> 4,986,403 (both <= 5,000,000).
"""

from __future__ import annotations

import copy
import json
import math
import re
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import MAX_INFERENCE_PARAMS
from models import ZoobotMultiStageNet, extract_spatial_from_maps


class BranchState:
    def __init__(self) -> None:
        self.active: str | None = None


class BranchConv2d(nn.Module):
    def __init__(self, base: nn.Conv2d, state: BranchState) -> None:
        super().__init__()
        self.base = base
        self._state = [state]  # list wrapper: keep it out of the module tree
        if base.kernel_size == (1, 1) and base.groups == 1:
            self.kind = "pw"
        elif base.groups > 1 and base.groups == base.in_channels:
            self.kind = "dw"
        else:
            self.kind = "full"
        self.lora_A = nn.ParameterDict()
        self.lora_B = nn.ParameterDict()
        self.delta = nn.ParameterDict()
        self.scaling: dict[str, float] = {}

    def add_branch(self, name: str, rank: int, alpha: float, dw_delta: bool, stem_delta: bool) -> None:
        w = self.base.weight
        if self.kind == "pw" and rank > 0:
            a = torch.empty(rank, w.shape[1], 1, 1, dtype=w.dtype, device=w.device)
            nn.init.kaiming_uniform_(a, a=math.sqrt(5.0))
            self.lora_A[name] = nn.Parameter(a)
            self.lora_B[name] = nn.Parameter(torch.zeros(w.shape[0], rank, 1, 1, dtype=w.dtype, device=w.device))
            self.scaling[name] = float(alpha) / float(rank)
        if (self.kind == "dw" and dw_delta) or (self.kind == "full" and stem_delta):
            self.delta[name] = nn.Parameter(torch.zeros_like(w))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = self._state[0].active
        has_d = b is not None and b in self.delta
        has_l = b is not None and b in self.lora_A
        if not (has_d or has_l):
            return self.base(x)
        w = self.base.weight + self.delta[b] if has_d else self.base.weight
        out = F.conv2d(x, w, self.base.bias, self.base.stride, self.base.padding, self.base.dilation, self.base.groups)
        if has_l:
            out = out + self.scaling[b] * F.conv2d(F.conv2d(x, self.lora_A[b]), self.lora_B[b])
        return out


class BranchBN(nn.Module):
    """Wraps timm BatchNormAct2d (BN + activation); each branch gets a deep copy initialised from the base stats."""

    def __init__(self, base: nn.Module, state: BranchState) -> None:
        super().__init__()
        self.base = base
        self._state = [state]
        self.branches = nn.ModuleDict()

    def add_branch(self, name: str) -> None:
        bn = copy.deepcopy(self.base)
        for p in bn.parameters():
            p.requires_grad_(True)
        self.branches[name] = bn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = self._state[0].active
        if b is not None and b in self.branches:
            return self.branches[b](x)
        return self.base(x)


def _set_child(root: nn.Module, dotted: str, new: nn.Module) -> None:
    parts = dotted.split(".")
    cur: Any = root
    for p in parts[:-1]:
        cur = cur[int(p)] if p.isdigit() else getattr(cur, p)
    if parts[-1].isdigit():
        cur[int(parts[-1])] = new
    else:
        setattr(cur, parts[-1], new)


class MultiBranchZoobot(nn.Module):
    def __init__(self, plain: ZoobotMultiStageNet) -> None:
        super().__init__()
        self.state = BranchState()
        self.backbone = plain.backbone
        self.head = plain.head
        self.num_features = int(plain.num_features)
        self.branch_heads = nn.ModuleDict()
        self.branch_specs: dict[str, dict[str, Any]] = {}
        # view-key -> branch used to produce it. "T" is the pass that owns logits + S_v4 (default: the base pass).
        self.roles: dict[str, str | None] = {"T": None}
        convs = [(n, m) for n, m in self.backbone.named_modules() if isinstance(m, nn.Conv2d)]
        bns = [(n, m) for n, m in self.backbone.named_modules() if isinstance(m, nn.BatchNorm2d)]
        self._convs: list[BranchConv2d] = []
        self._bns: list[BranchBN] = []
        for n, m in convs:
            w = BranchConv2d(m, self.state)
            _set_child(self.backbone, n, w)
            self._convs.append(w)
        for n, m in bns:
            w = BranchBN(m, self.state)
            _set_child(self.backbone, n, w)
            self._bns.append(w)
        for p in list(self.backbone.parameters()) + list(self.head.parameters()):
            p.requires_grad_(False)

    # ---- branch management -------------------------------------------------
    def add_branch(self, name: str, rank: int, alpha: float, dw_delta: bool = True, stem_delta: bool = True,
                   own_bn: bool = True, head: bool = False, num_classes: int = 5) -> None:
        assert re.fullmatch(r"[a-z][a-z0-9_]*", name), name
        assert name not in self.branch_specs
        for c in self._convs:
            c.add_branch(name, rank, alpha, dw_delta, stem_delta)
        if own_bn:
            for b in self._bns:
                b.add_branch(name)
        if head:
            self.branch_heads[name] = nn.Linear(self.num_features, num_classes)
        self.branch_specs[name] = dict(rank=rank, alpha=alpha, dw_delta=dw_delta, stem_delta=stem_delta,
                                       own_bn=own_bn, head=head, num_classes=num_classes)
        self.roles[name] = name

    def set_roles(self, roles: dict[str, str | None]) -> None:
        assert "T" in roles, "roles must define the T view"
        for v, b in roles.items():
            assert b is None or b in self.branch_specs, (v, b)
        self.roles = dict(roles)

    @property
    def views(self) -> list[str]:
        return [v for v in self.roles if v != "T"]

    def branch_parameters(self, name: str) -> dict[str, list[nn.Parameter]]:
        groups: dict[str, list[nn.Parameter]] = {"lora": [], "dense": [], "bn": [], "head": []}
        for c in self._convs:
            if name in c.lora_A:
                groups["lora"] += [c.lora_A[name], c.lora_B[name]]
            if name in c.delta:
                groups["dense"].append(c.delta[name])
        for b in self._bns:
            if name in b.branches:
                groups["bn"] += list(b.branches[name].parameters())
        if name in self.branch_heads:
            groups["head"] += list(self.branch_heads[name].parameters())
        return groups

    def branch_bn_modules(self, name: str) -> list[nn.Module]:
        return [b.branches[name] for b in self._bns if name in b.branches]

    def train(self, mode: bool = True) -> "MultiBranchZoobot":
        super().train(mode)
        for b in self._bns:
            b.base.eval()  # base (champion) BN stats are NEVER touched
        return self

    # ---- forward -------------------------------------------------------------
    def forward_multilayer(self, x: torch.Tensor, branch: str | None = None) -> dict[str, torch.Tensor]:
        self.state.active = branch
        try:
            bb = self.backbone
            h = bb.bn1(bb.conv_stem(x))
            b5_out: torch.Tensor | None = None
            for idx, blk in enumerate(bb.blocks):
                h = blk(h)
                if idx == 5:
                    b5_out = h
            fm = bb.bn2(bb.conv_head(h))
        finally:
            self.state.active = None
        assert b5_out is not None
        out = extract_spatial_from_maps(fm, b5_out)
        if branch is None:
            out["logits"] = self.head(out["emb_final"])
        elif branch in self.branch_heads:
            out["logits"] = self.branch_heads[branch](out["emb_final"])
        return out

    # ---- export --------------------------------------------------------------
    def count_inference_elements(self) -> int:
        return sum(v.numel() for v in self.state_dict().values())

    def export(self) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
        sd = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        n = sum(v.numel() for v in sd.values())
        if n > MAX_INFERENCE_PARAMS:
            raise RuntimeError(f"Compliance violation: {n:,} > {MAX_INFERENCE_PARAMS:,}")
        meta = {"format": "v5_multibranch", "branch_specs": json.dumps(self.branch_specs),
                "roles": json.dumps(self.roles), "elements": str(n)}
        return sd, meta

    @classmethod
    def from_export(cls, sd: dict[str, torch.Tensor], meta: dict[str, str]) -> "MultiBranchZoobot":
        n = sum(v.numel() for v in sd.values())
        if n > MAX_INFERENCE_PARAMS:
            raise RuntimeError(f"Compliance violation on load: {n:,} > {MAX_INFERENCE_PARAMS:,}")
        net = cls(ZoobotMultiStageNet(num_classes=5, pretrained=False))
        for name, spec in json.loads(meta["branch_specs"]).items():
            net.add_branch(name, **spec)
        if "roles" in meta:
            net.set_roles(json.loads(meta["roles"]))
        net.load_state_dict(sd, strict=True)
        return net


# ---------------------------------------------------------------------------
# Full-FT helpers (champion recipe, ported from branch zoobot-final)
# ---------------------------------------------------------------------------

def llrd_param_groups(model: ZoobotMultiStageNet, base_lr: float, weight_decay: float, llrd: float = 0.80) -> list[dict[str, Any]]:
    """Layer-wise LR decay: stem=0, blocks.0..6=1..7, conv_head/bn2=8, head=9."""
    max_layer = 9

    def _lid(name: str) -> int:
        if name.startswith("conv_stem") or name.startswith("bn1"):
            return 0
        m = re.match(r"blocks\.(\d+)\.", name)
        if m:
            return int(m.group(1)) + 1
        return 8

    buckets: dict[tuple[int, float], list[nn.Parameter]] = {}
    for name, p in model.backbone.named_parameters():
        if p.requires_grad:
            wd = 0.0 if (p.ndim <= 1 or name.endswith(".bias")) else weight_decay
            buckets.setdefault((_lid(name), wd), []).append(p)
    for name, p in model.head.named_parameters():
        if p.requires_grad:
            wd = 0.0 if (p.ndim <= 1 or name.endswith(".bias")) else weight_decay
            buckets.setdefault((max_layer, wd), []).append(p)
    return [
        {"params": ps, "lr": base_lr * (llrd ** (max_layer - lid)), "weight_decay": wd}
        for (lid, wd), ps in sorted(buckets.items())
    ]


class ModelEMA:
    """EMA over params AND float buffers (BN running stats lerp'd so EMA weights & stats stay in sync)."""

    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = float(decay)
        self.num_updates = 0
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        for e, p in zip(self.module.parameters(), model.parameters()):
            e.lerp_(p.detach(), 1.0 - d)
        for e, b in zip(self.module.buffers(), model.buffers()):
            if e.is_floating_point():
                e.lerp_(b.detach(), 1.0 - d)
            else:
                e.copy_(b)


class TensorEMA:
    """EMA over an explicit list of tensors (adapter branch params + its BN buffers only)."""

    def __init__(self, tensors: list[torch.Tensor], decay: float) -> None:
        self.decay = float(decay)
        self.num_updates = 0
        self.src = tensors
        self.shadow = [t.detach().clone() for t in tensors]

    @torch.no_grad()
    def update(self) -> None:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        for s, t in zip(self.shadow, self.src):
            if s.is_floating_point():
                s.lerp_(t.detach(), 1.0 - d)
            else:
                s.copy_(t)

    @torch.no_grad()
    def swap(self) -> None:
        for s, t in zip(self.shadow, self.src):
            tmp = t.detach().clone()
            t.copy_(s)
            s.copy_(tmp)
