"""Encodeur de la modalite "NDVI" : transforme les 7 valeurs mensuelles de NDVI
(avril a octobre) en une representation de dimension fixe, via un petit reseau
(MLP) a une seule couche cachee."""

from __future__ import annotations

from torch import nn


class NdviEncoder(nn.Module):
    """Petit reseau (une couche lineaire + une activation ReLU) qui resume les
    7 valeurs mensuelles de NDVI en un vecteur de `hidden_dim` nombres."""

    def __init__(self, in_dim: int = 7, hidden_dim: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),  # combine les 7 valeurs d'entree
            nn.ReLU(),  # introduit une non-linearite (sinon ce serait juste une matrice)
        )
        self.out_dim = hidden_dim

    def forward(self, x):
        """Recoit un batch de vecteurs NDVI (7 valeurs) et renvoie leur representation."""
        return self.net(x)
