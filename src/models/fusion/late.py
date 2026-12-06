from __future__ import annotations

import torch
from torch import nn


class LateFusion(nn.Module):
    """Fusion tardive (alternative a la concatenation pour la baseline "fusion simple") :
    une petite tete lineaire par modalite produit sa propre prediction, puis on moyenne
    les predictions (ponderee par le masque de presence). Contrairement aux autres
    modules de fusion, celui-ci produit DIRECTEMENT la prediction finale (pas une
    representation a passer a une tete commune) -- voir `produces_final_output`."""

    produces_final_output = True

    def __init__(self, input_dims: dict[str, int]) -> None:
        super().__init__()
        self.heads = nn.ModuleDict({m: nn.Linear(d, 1) for m, d in input_dims.items()})

    def forward(self, reps: dict[str, torch.Tensor], masks: dict[str, torch.Tensor]) -> torch.Tensor:
        preds, weights = [], []
        for m, head in self.heads.items():
            preds.append(head(reps[m]).squeeze(-1) * masks[m])
            weights.append(masks[m])
        stacked_preds = torch.stack(preds, dim=-1)
        stacked_weights = torch.stack(weights, dim=-1)
        denom = stacked_weights.sum(dim=-1).clamp(min=1e-6)
        return (stacked_preds * stacked_weights).sum(dim=-1) / denom
