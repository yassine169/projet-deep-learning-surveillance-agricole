"""Fixe les graines aleatoires pour que les resultats soient reproductibles.

Sans ca, relancer le meme entrainement deux fois donnerait des resultats legerement
differents a chaque fois (ordre aleatoire des lots, initialisation des poids...).
"""

from __future__ import annotations

import random

import numpy as np


def set_seed(seed: int) -> None:
    """Fixe la meme graine pour le module random de Python, NumPy, et PyTorch (si
    installe). A appeler une seule fois, au tout debut d'un entrainement."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        # PyTorch n'est pas forcement installe dans tous les contextes (ex. un script
        # qui ne fait que de la preparation de donnees) -- ce n'est pas bloquant.
        pass
