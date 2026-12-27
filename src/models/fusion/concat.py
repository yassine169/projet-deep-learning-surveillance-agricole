"""Module de fusion "concatenation" : la baseline la plus simple pour combiner
plusieurs modalites (sert de point de comparaison face a la fusion FiLM+GMU)."""

from __future__ import annotations

import torch
from torch import nn


class ConcatFusion(nn.Module):
    """Fusion intermediaire naive (baseline) : concatenation brute des representations,
    sans modulation conditionnelle (contrairement a film_gmu.py)."""

    def __init__(self, input_dims: dict[str, int]) -> None:
        super().__init__()
        # La dimension de sortie est juste la somme des dimensions de chaque modalite.
        self.out_dim = sum(input_dims.values())

    def forward(self, reps: dict[str, torch.Tensor], masks: dict[str, torch.Tensor]) -> torch.Tensor:
        """Met toutes les representations bout a bout (dans un ordre toujours identique,
        d'ou le tri alphabetique des cles) apres avoir mis a zero celles qui sont
        marquees comme absentes par le masque."""
        ordered = sorted(reps.keys())
        masked = [reps[k] * masks[k].unsqueeze(-1) for k in ordered]
        return torch.cat(masked, dim=-1)
