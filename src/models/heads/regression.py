"""Tete de prediction finale : transforme la representation fusionnee (un vecteur
de nombres) en une seule valeur, le rendement de mais predit (en bu/acre)."""

from __future__ import annotations

from torch import nn


class RegressionHead(nn.Module):
    """Petit reseau (2 couches lineaires + ReLU) qui reduit la representation
    fusionnee a une seule valeur continue : la prediction de rendement."""

    def __init__(self, in_dim: int, hidden_dim: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),  # une seule sortie : le rendement predit
        )

    def forward(self, z):
        """squeeze(-1) retire la derniere dimension (de taille 1) pour renvoyer un
        vecteur de predictions plutot qu'une matrice a une seule colonne."""
        return self.net(z).squeeze(-1)
