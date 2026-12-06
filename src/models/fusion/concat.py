from __future__ import annotations

import torch
from torch import nn


class ConcatFusion(nn.Module):
    """Fusion intermediaire naive (baseline) : concatenation brute des representations,
    sans modulation conditionnelle (contrairement a film_gmu.py)."""

    def __init__(self, input_dims: dict[str, int]) -> None:
        super().__init__()
        self.out_dim = sum(input_dims.values())

    def forward(self, reps: dict[str, torch.Tensor], masks: dict[str, torch.Tensor]) -> torch.Tensor:
        ordered = sorted(reps.keys())
        masked = [reps[k] * masks[k].unsqueeze(-1) for k in ordered]
        return torch.cat(masked, dim=-1)
