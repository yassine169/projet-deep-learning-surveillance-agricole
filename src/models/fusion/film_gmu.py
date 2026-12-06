from __future__ import annotations

import torch
from torch import nn


class FiLMGenerator(nn.Module):
    def __init__(self, cond_dim: int, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Linear(cond_dim, 2 * out_dim)
        self.out_dim = out_dim

    def forward(self, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gamma_beta = self.net(cond)
        gamma, beta = gamma_beta[:, : self.out_dim], gamma_beta[:, self.out_dim :]
        return gamma, beta


class FiLMGMUFusion(nn.Module):
    """Architecture retenue en Tache 3 (docs/partie_B_fusion.md, B.3) : le comte (condition
    categorielle) module, via FiLM, les representations continues (meteo, NDVI) ; une porte
    GMU apprend ensuite a ponderer leur contribution relative. Necessite une representation
    "county" explicite dans `reps` comme variable de conditionnement."""

    def __init__(self, input_dims: dict[str, int], cond_key: str = "county") -> None:
        super().__init__()
        if cond_key not in input_dims:
            raise ValueError(f"FiLMGMUFusion necessite une modalite de conditionnement '{cond_key}'")
        self.cond_key = cond_key
        cond_dim = input_dims[cond_key]
        self.continuous_keys = sorted(k for k in input_dims if k != cond_key)

        self.film = nn.ModuleDict(
            {k: FiLMGenerator(cond_dim, input_dims[k]) for k in self.continuous_keys}
        )
        continuous_dim = sum(input_dims[k] for k in self.continuous_keys)
        self.gate = nn.Linear(continuous_dim, continuous_dim)
        self.out_dim = cond_dim + continuous_dim

    def forward(self, reps: dict[str, torch.Tensor], masks: dict[str, torch.Tensor]) -> torch.Tensor:
        cond = reps[self.cond_key]
        modulated = []
        for k in self.continuous_keys:
            gamma, beta = self.film[k](cond)
            h = reps[k] * masks[k].unsqueeze(-1)
            modulated.append(gamma * h + beta)
        u = torch.cat(modulated, dim=-1)
        g = torch.sigmoid(self.gate(u))
        z_continuous = g * u
        return torch.cat([cond, z_continuous], dim=-1)
