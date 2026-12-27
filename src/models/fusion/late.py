"""Module de fusion "tardive" (late fusion) : autre baseline possible pour la
"fusion simple" -- au lieu de combiner les representations avant la prediction,
chaque modalite produit sa propre prediction, puis on moyenne ces predictions."""

from __future__ import annotations

import torch
from torch import nn


class LateFusion(nn.Module):
    """Fusion tardive (alternative a la concatenation pour la baseline "fusion simple") :
    une petite tete lineaire par modalite produit sa propre prediction, puis on moyenne
    les predictions (ponderee par le masque de presence). Contrairement aux autres
    modules de fusion, celui-ci produit DIRECTEMENT la prediction finale (pas une
    representation a passer a une tete commune) -- voir `produces_final_output`."""

    # Indique a MultimodalModel qu'il ne faut PAS ajouter de RegressionHead apres ce
    # module : il renvoie deja directement une prediction de rendement.
    produces_final_output = True

    def __init__(self, input_dims: dict[str, int]) -> None:
        super().__init__()
        # Une mini-tete (1 couche lineaire -> 1 nombre) par modalite.
        self.heads = nn.ModuleDict({m: nn.Linear(d, 1) for m, d in input_dims.items()})

    def forward(self, reps: dict[str, torch.Tensor], masks: dict[str, torch.Tensor]) -> torch.Tensor:
        """Chaque modalite presente "vote" sa propre prediction de rendement ; la
        prediction finale est la moyenne de ces votes, ponderee par le masque de
        presence (une modalite absente ne compte pas dans la moyenne)."""
        preds, weights = [], []
        for m, head in self.heads.items():
            preds.append(head(reps[m]).squeeze(-1) * masks[m])
            weights.append(masks[m])
        stacked_preds = torch.stack(preds, dim=-1)
        stacked_weights = torch.stack(weights, dim=-1)
        # clamp(min=1e-6) evite une division par zero si, par accident, toutes les
        # modalites sont absentes en meme temps pour un exemple.
        denom = stacked_weights.sum(dim=-1).clamp(min=1e-6)
        return (stacked_preds * stacked_weights).sum(dim=-1) / denom
