"""Encodeur de la modalite "meteo" : transforme les 2 valeurs continues (temperature
moyenne, precipitations cumulees) en une representation de dimension fixe, via un
petit reseau (MLP) a deux couches cachees."""

from __future__ import annotations

from torch import nn


class WeatherEncoder(nn.Module):
    """Petit reseau (2 couches lineaires + ReLU) qui resume les 2 valeurs
    meteo d'entree en un vecteur de `hidden_dim` nombres."""

    def __init__(self, in_dim: int = 2, hidden_dim: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.out_dim = hidden_dim

    def forward(self, x):
        """Recoit un batch de vecteurs meteo (temperature, pluie) et renvoie leur representation."""
        return self.net(x)
