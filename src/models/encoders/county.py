from __future__ import annotations

from torch import nn


class CountyEncoder(nn.Module):
    """Embedding appris par comte. L'indice 0 (token "comte inconnu") est partage par
    tous les comtes de validation/test, jamais vus au train (decoupage par entite,
    Tache 3) -- voir docs/rapport/rapport_tache4.md pour l'analyse de cette limite."""

    def __init__(self, vocab_size: int, emb_dim: int = 8) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim)
        self.out_dim = emb_dim

    def forward(self, county_idx):
        return self.embedding(county_idx)
