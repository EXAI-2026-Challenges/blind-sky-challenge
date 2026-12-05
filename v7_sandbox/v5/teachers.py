"""Training-only frozen Zoobot foundation teachers (> 5M; NEVER saved to weights/, NEVER loaded by predict).

Downloaded once (pinned commit SHA) into base/teachers/*.safetensors with provenance in base/teachers/SOURCE.txt,
then always loaded offline from there.
"""

from __future__ import annotations

from datetime import date
import os
from pathlib import Path

import timm
import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

TEACHER_DIR = Path(os.environ.get("BLINDSKY_TEACHER_DIR", "base/teachers"))

# name -> (HF repo, pinned commit SHA, timm arch, embedding dim)
TEACHERS: dict[str, tuple[str, str, str, int]] = {
    "nano": ("mwalmsley/zoobot-encoder-convnext_nano", "494bae25811233bb6cec2389322b09866bfdbe08", "convnext_nano", 640),
    "base": ("mwalmsley/zoobot-encoder-convnext_base", "83443aa79fbec1618360e422f66994ec5b809508", "convnext_base", 1024),
}


def teacher_path(name: str) -> Path:
    return TEACHER_DIR / f"zoobot_convnext_{name}.safetensors"


def download_teacher(name: str) -> Path:
    out = teacher_path(name)
    if out.is_file():
        return out
    from huggingface_hub import hf_hub_download

    repo, sha, arch, _ = TEACHERS[name]
    p = hf_hub_download(repo_id=repo, filename="pytorch_model.bin", revision=sha)
    sd = torch.load(p, map_location="cpu", weights_only=True)
    sd = {k: v.contiguous().clone() for k, v in sd.items()}
    m = timm.create_model(arch, pretrained=False, num_classes=0)
    res = m.load_state_dict(sd, strict=False)
    assert not res.missing_keys, f"teacher {name} missing keys: {res.missing_keys[:5]}"
    sd = {k: v for k, v in m.state_dict().items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(sd, str(out), metadata={"repo": repo, "sha": sha, "arch": arch})
    n = sum(v.numel() for v in sd.values())
    with open(TEACHER_DIR / "SOURCE.txt", "a", encoding="utf-8") as f:
        f.write(
            f"Repo ID: {repo}\nURL: https://huggingface.co/{repo}\nCommit SHA: {sha}\n"
            f"Download Date: {date.today().isoformat()}\nArch: timm {arch}\nElements: {n}\n"
            f"Usage: TRAINING-ONLY frozen teacher (never in weights/, never loaded by predict)\n\n"
        )
    return out


def load_teacher(name: str, device: torch.device) -> nn.Module:
    _, _, arch, _ = TEACHERS[name]
    m = timm.create_model(arch, pretrained=False, num_classes=0)
    m.load_state_dict(load_file(str(teacher_path(name)), device="cpu"), strict=True)
    m = m.to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def teacher_embed(t: nn.Module, x01_224: torch.Tensor) -> dict[str, torch.Tensor]:
    """Frozen teacher on 224_unit [0,1] pixels: pooled+head-normed global embedding and 3x3-centre embedding."""
    fm = t.forward_features(x01_224)  # (B, C, 7, 7)
    norm = getattr(getattr(t, "head", None), "norm", None)

    def _pool(z: torch.Tensor) -> torch.Tensor:
        z = z.mean(dim=(-2, -1), keepdim=True)
        if norm is not None:
            z = norm(z)
        return z.flatten(1)

    h, w = fm.shape[-2:]
    ch, cw = h // 2, w // 2
    return {"emb_final": _pool(fm), "emb_ctr": _pool(fm[:, :, ch - 1:ch + 2, cw - 1:cw + 2])}
