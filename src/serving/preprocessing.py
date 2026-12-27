"""Transforme une requete API (donnees brutes envoyees par l'utilisateur) en tenseurs PyTorch
prets a etre donnes au modele -- en reutilisant EXACTEMENT les memes fonctions que celles du
pipeline d'entrainement, pour garantir que l'inference "voit" les donnees de la meme facon que
pendant l'entrainement (Tache 6, Partie A.3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.data.dataset import NDVI_COLUMNS, NDVI_MONTHS, WEATHER_COLUMNS, _normalize
from src.serving.model_loader import ServedModel, county_index


def _build_request_row(
    fips: str | None,
    avg_temp_nasa: float | None,
    rainfall_mm_nasa: float | None,
    ndvi_by_month: dict[int, float] | None,
) -> pd.DataFrame:
    """Range les champs de la requete dans une seule ligne de tableau (DataFrame), avec une
    colonne par variable -- une valeur absente devient `NaN` (not a number), le marqueur pandas
    standard pour "valeur manquante"."""
    row: dict[str, object] = {"fips": fips}
    row["avg_temp_nasa"] = avg_temp_nasa if avg_temp_nasa is not None else float("nan")
    row["rainfall_mm_nasa"] = rainfall_mm_nasa if rainfall_mm_nasa is not None else float("nan")
    ndvi_by_month = ndvi_by_month or {}
    for month in NDVI_MONTHS:
        row[f"ndvi_{month:02d}"] = ndvi_by_month.get(month, float("nan"))
    return pd.DataFrame([row])


def preprocess_request(
    served: ServedModel,
    fips: str | None,
    avg_temp_nasa: float | None,
    rainfall_mm_nasa: float | None,
    ndvi_by_month: dict[int, float] | None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], list[str], list[str]]:
    """Reutilise EXACTEMENT `_normalize` du pipeline d'entrainement (src/data/dataset.py),
    pas une reimplementation -- garantit que la meme formule de normalisation s'applique a
    l'entrainement et a l'inference (Tache 6, Partie A.3). Gestion des modalites manquantes
    conforme a l'etude de robustesse de la Tache 5 Partie D.1 (masque a 0, zeros en entree)."""
    modalities = served.model_cfg["modalities"]
    df = _build_request_row(fips, avg_temp_nasa, rainfall_mm_nasa, ndvi_by_month)

    # Normalise meteo/NDVI avec les MEMES moyennes/ecarts-types calcules sur le train a
    # l'entrainement (jamais recalcules ici) -- sinon la mise a l'echelle serait incoherente.
    if "weather" in modalities:
        df = _normalize(df, WEATHER_COLUMNS, served.normalization_stats)
    if "ndvi" in modalities:
        df = _normalize(df, NDVI_COLUMNS, served.normalization_stats)

    row = df.iloc[0]
    inputs: dict[str, torch.Tensor] = {}
    mask: dict[str, torch.Tensor] = {}
    modalities_used: list[str] = []
    missing_modalities: list[str] = []

    # Modalite "comte" : un index numerique + un masque (1 = present, 0 = absent). Meme absent,
    # on donne quand meme l'indice "comte inconnu" au modele (il faut toujours une valeur).
    if "county" in modalities:
        idx = county_index(served, fips)
        inputs["county"] = torch.tensor([idx], dtype=torch.long)
        mask["county"] = torch.tensor([1.0 if fips is not None else 0.0])
        if fips is not None:
            modalities_used.append("county")
        else:
            missing_modalities.append("county")

    # Modalite "meteo" : 2 valeurs continues (temperature, pluie). Si absente, on remplace les
    # NaN par des zeros (le reseau ne sait pas traiter un NaN) et le masque indique "absent".
    if "weather" in modalities:
        present = avg_temp_nasa is not None and rainfall_mm_nasa is not None
        values = row[WEATHER_COLUMNS].to_numpy(dtype="float32")
        values = np.nan_to_num(values, nan=0.0)
        inputs["weather"] = torch.from_numpy(values).unsqueeze(0)
        mask["weather"] = torch.tensor([1.0 if present else 0.0])
        if present:
            modalities_used.append("weather")
        else:
            missing_modalities.append("weather")

    # Modalite "NDVI" : 7 valeurs continues (une par mois, avril a octobre). Consideree
    # "absente" seulement si TOUS les mois manquent (un mois seul manquant reste tolere).
    if "ndvi" in modalities:
        values = row[NDVI_COLUMNS].to_numpy(dtype="float32")
        present = not np.isnan(values).all()
        values = np.nan_to_num(values, nan=0.0)
        inputs["ndvi"] = torch.from_numpy(values).unsqueeze(0)
        mask["ndvi"] = torch.tensor([1.0 if present else 0.0])
        if present:
            modalities_used.append("ndvi")
        else:
            missing_modalities.append("ndvi")

    return inputs, mask, modalities_used, missing_modalities
