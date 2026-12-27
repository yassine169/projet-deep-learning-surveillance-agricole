"""Assemble le modele complet (encodeurs + fusion + tete de prediction) a partir
d'un simple fichier de configuration YAML (configs/models/*.yaml) -- Tache 4, C.1 :
on peut changer d'encodeur ou de module de fusion en editant seulement la config,
sans jamais toucher au code de ce fichier ni a celui de l'entrainement."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import yaml
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.dataset import NDVI_COLUMNS, WEATHER_COLUMNS
from src.models.encoders.county import CountyEncoder
from src.models.encoders.ndvi import NdviEncoder
from src.models.encoders.weather import WeatherEncoder
from src.models.fusion.concat import ConcatFusion
from src.models.fusion.film_gmu import FiLMGMUFusion
from src.models.fusion.late import LateFusion
from src.models.heads.regression import RegressionHead

# Associe le nom ecrit dans configs/models/*.yaml (cle "fusion.name") a la vraie
# classe Python a instancier.
FUSION_REGISTRY = {"concat": ConcatFusion, "late": LateFusion, "film_gmu": FiLMGMUFusion}


def load_model_config(path: str | Path) -> dict:
    """Charge un fichier configs/models/<variant>.yaml (modalites utilisees,
    encodeurs, module de fusion choisi, hyperparametres...)."""
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


class MultimodalModel(nn.Module):
    """Assemble encodeurs + fusion + tete a partir d'un fichier configs/models/*.yaml,
    sans jamais modifier ce fichier pour changer d'encodeur/fusion (Tache 4, C.1)."""

    def __init__(self, cfg: dict, county_vocab_size: int) -> None:
        super().__init__()
        self.modalities: list[str] = cfg["modalities"]
        self.modality_dropout_p: float = cfg.get("modality_dropout", 0.0)

        encoders: dict[str, nn.Module] = {}
        input_dims: dict[str, int] = {}

        # On ne cree un encodeur que pour les modalites demandees par CETTE variante
        # de modele (ex. le modele "unimodal_weather" n'a pas d'encodeur NDVI/comte).
        if "county" in self.modalities:
            emb_dim = cfg["encoders"]["county"]["emb_dim"]
            encoders["county"] = CountyEncoder(county_vocab_size, emb_dim)
            input_dims["county"] = emb_dim
        if "weather" in self.modalities:
            hidden_dim = cfg["encoders"]["weather"]["hidden_dim"]
            encoders["weather"] = WeatherEncoder(len(WEATHER_COLUMNS), hidden_dim)
            input_dims["weather"] = hidden_dim
        if "ndvi" in self.modalities:
            hidden_dim = cfg["encoders"]["ndvi"]["hidden_dim"]
            encoders["ndvi"] = NdviEncoder(len(NDVI_COLUMNS), hidden_dim)
            input_dims["ndvi"] = hidden_dim

        self.encoders = nn.ModuleDict(encoders)

        # Le module de fusion choisi dans la config (concat / late / film_gmu).
        fusion_name = cfg["fusion"]["name"]
        fusion_cls = FUSION_REGISTRY[fusion_name]
        self.fusion = fusion_cls(input_dims)

        # LateFusion produit deja directement une prediction (pas besoin de tete finale) ;
        # les autres modules de fusion renvoient une representation qu'il faut encore
        # passer a une RegressionHead pour obtenir la prediction.
        self.produces_final_output = getattr(self.fusion, "produces_final_output", False)
        self.head = None if self.produces_final_output else RegressionHead(self.fusion.out_dim)

    def forward(
        self,
        inputs: dict[str, torch.Tensor],
        mask: dict[str, torch.Tensor],
        apply_modality_dropout: bool = False,
    ) -> torch.Tensor:
        """Passe avant complete : encode chaque modalite presente, applique
        eventuellement le "modality dropout" (Tache 4, C.2.3), fusionne, puis
        produit la prediction finale de rendement."""
        # Chaque encodeur transforme sa modalite brute en une representation apprise.
        reps = {m: enc(inputs[m]) for m, enc in self.encoders.items()}

        effective_mask = dict(mask)
        if apply_modality_dropout and self.training and self.modality_dropout_p > 0:
            # "Modality dropout" : pendant l'entrainement seulement, on masque au
            # hasard une modalite meme quand elle est presente, pour habituer le
            # reseau a fonctionner meme quand elle manquera reellement (ex. NDVI
            # couvert par les nuages). On ne masque jamais le comte, qui sert de
            # variable de conditionnement indispensable a FiLM.
            for m in reps:
                if m == "county":
                    continue
                drop = (torch.rand_like(effective_mask[m]) < self.modality_dropout_p).float()
                effective_mask[m] = effective_mask[m] * (1 - drop)

        fused = self.fusion(reps, effective_mask)
        if self.produces_final_output:
            return fused
        return self.head(fused)
