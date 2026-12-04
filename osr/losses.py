"""Auxiliary anti-collapse losses for Galaxy OSR v3."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SupConLoss(nn.Module):
    """Supervised Contrastive Loss (Khosla et al., 2020) over L2-normalized projection features.

    Pulls same-class embeddings into tight hyperspherical clusters and pushes distinct classes
    apart without encouraging unbounded logit norms, counteracting neural collapse.
    """

    def __init__(self, temperature: float = 0.10) -> None:
        super().__init__()
        self.temperature = float(temperature)

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: (B, D) raw or L2-normalized projection vectors.
            labels: (B,) int64 class indices.
        """
        z = F.normalize(features.float(), dim=-1)
        bsz = z.size(0)
        if bsz < 2:
            return z.new_zeros(())

        device = z.device
        labels = labels.view(-1, 1)
        pos_mask = torch.eq(labels, labels.T).float().to(device)
        eye = torch.eye(bsz, device=device, dtype=torch.float32)
        pos_mask = pos_mask * (1.0 - eye)  # exclude self

        # Similarity logits with numerical stability shift
        sim = torch.matmul(z, z.T) / self.temperature
        sim = sim - sim.max(dim=1, keepdim=True).values.detach()

        # Mask out self-contrast from denominator
        logits_mask = 1.0 - eye
        exp_sim = torch.exp(sim) * logits_mask
        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True).clamp_min(1e-12))

        pos_counts = pos_mask.sum(dim=1)
        valid = pos_counts > 0
        if not torch.any(valid):
            return z.new_zeros(())

        mean_log_prob_pos = (pos_mask * log_prob).sum(dim=1)[valid] / pos_counts[valid]
        return -mean_log_prob_pos.mean()
