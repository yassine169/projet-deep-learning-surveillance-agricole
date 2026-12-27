"""Module de fusion retenu pour ce projet (Tache 3, choix argumente par l'ANOVA :
le comte explique 45,1% de la variance du rendement). Combine deux mecanismes :

- FiLM (Feature-wise Linear Modulation) : le comte "regle" (module) comment la
  meteo et le NDVI doivent etre transformes, via deux vecteurs appris (gamma, beta).
- GMU (Gated Multimodal Unit) : une porte apprise decide combien chaque modalite
  continue doit peser dans la representation finale.
"""

from __future__ import annotations

import torch
from torch import nn


class FiLMGenerator(nn.Module):
    """A partir d'une representation de conditionnement (ici, l'embedding du comte),
    produit les deux vecteurs gamma (multiplicatif) et beta (additif) utilises par
    FiLM pour moduler une autre modalite : FiLM(h) = gamma * h + beta."""

    def __init__(self, cond_dim: int, out_dim: int) -> None:
        super().__init__()
        # Une seule couche lineaire qui produit gamma ET beta d'un coup (d'ou le 2 *).
        self.net = nn.Linear(cond_dim, 2 * out_dim)
        self.out_dim = out_dim

    def forward(self, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Separe la sortie unique du reseau en deux moities : gamma (premiere
        moitie) et beta (deuxieme moitie)."""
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
        # Toutes les modalites SAUF celle de conditionnement (meteo, NDVI...), triees
        # pour que l'ordre de concatenation soit toujours le meme.
        self.continuous_keys = sorted(k for k in input_dims if k != cond_key)

        # Un generateur FiLM (gamma, beta) different par modalite continue : la meteo
        # et le NDVI ne sont pas modules de la meme facon par le comte.
        self.film = nn.ModuleDict(
            {k: FiLMGenerator(cond_dim, input_dims[k]) for k in self.continuous_keys}
        )
        continuous_dim = sum(input_dims[k] for k in self.continuous_keys)
        # La porte GMU : une couche lineaire + sigmoid (plus bas, dans forward_with_gate)
        # qui transforme le vecteur concatene en un poids entre 0 et 1 par dimension.
        self.gate = nn.Linear(continuous_dim, continuous_dim)
        self.out_dim = cond_dim + continuous_dim

    def forward(self, reps: dict[str, torch.Tensor], masks: dict[str, torch.Tensor]) -> torch.Tensor:
        """Passe avant standard : ne renvoie que la representation fusionnee (sans
        la valeur de la porte GMU, voir forward_with_gate si on en a besoin)."""
        return self.forward_with_gate(reps, masks)[0]

    def forward_with_gate(
        self, reps: dict[str, torch.Tensor], masks: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Identique a forward(), mais renvoie aussi la valeur de la porte GMU par
        exemple -- utilise pour l'explicabilite (Tache 5, Partie E.2 : cartes FiLM/GMU)."""
        # L'embedding du comte sert de variable de conditionnement pour FiLM.
        cond = reps[self.cond_key]
        modulated = []
        for k in self.continuous_keys:
            # (gamma, beta) sont calcules a partir du comte, puis appliques a la
            # representation de la modalite k : gamma * h + beta (modulation FiLM).
            gamma, beta = self.film[k](cond)
            # On met a zero la representation si la modalite est marquee absente
            # par le masque (avant meme d'appliquer la modulation).
            h = reps[k] * masks[k].unsqueeze(-1)
            modulated.append(gamma * h + beta)
        # Les representations modulees (meteo, NDVI) sont mises bout a bout...
        u = torch.cat(modulated, dim=-1)
        # ...puis la porte GMU (sigmoid -> valeur entre 0 et 1) decide, dimension par
        # dimension, combien de ce signal continu garder.
        g = torch.sigmoid(self.gate(u))
        z_continuous = g * u
        # La representation finale colle le comte (jamais module/porte) et la partie
        # continue filtree par la porte GMU.
        return torch.cat([cond, z_continuous], dim=-1), g
