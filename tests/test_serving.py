"""Tests de COHERENCE ENTRAINEMENT/INFERENCE (Tache 6, Partie A.1 et A.3).

Le risque teste ici : que le code qui sert les predictions en production (dans src/serving/)
se mette, avec le temps, a preparer les donnees differemment du code utilise pendant
l'entrainement (dans src/data/dataset.py). Si c'etait le cas, le modele recevrait en
production des entrees legerement differentes de celles sur lesquelles il a appris, et ses
predictions seraient fausses sans qu'aucune erreur ne soit visible.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from src.data.dataset import MultimodalDataset, collate_fn, load_county_vocab
from src.models.multimodal import MultimodalModel, load_model_config
from src.serving.preprocessing import preprocess_request

VARIANT = "fusion_retenue_optimized"


def _raw_checkpoint_model() -> tuple[MultimodalModel, dict, dict]:
    """Recharge le modele directement depuis son fichier .pt d'origine (le checkpoint brut),
    sans passer par le registre MLflow -- sert de "reference" pour comparer."""
    model_dir = Path("models") / VARIANT
    model_cfg = load_model_config(model_dir / "model_config.yaml")
    county_vocab = load_county_vocab(model_dir / "county_vocab.json")
    model = MultimodalModel(model_cfg, len(county_vocab))
    model.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu"))
    model.eval()
    return model, model_cfg, county_vocab


def _first_test_row() -> dict:
    import pandas as pd

    df = pd.read_csv("data/processed/test.csv", dtype={"fips": str})
    return df.iloc[0].to_dict()


def test_production_model_matches_raw_checkpoint(served_model):
    """Tache 6, Partie A.1 : test de non-regression -- le modele charge depuis le registre
    MLflow doit produire EXACTEMENT la meme sortie que le modele charge depuis son
    checkpoint d'origine, sur le meme exemple."""
    served = served_model
    raw_model, raw_cfg, raw_vocab = _raw_checkpoint_model()
    assert served.model_cfg["modalities"] == raw_cfg["modalities"]
    assert served.county_vocab == raw_vocab

    row = _first_test_row()
    inputs, mask, _, _ = preprocess_request(
        served,
        fips=row["fips"],
        avg_temp_nasa=row["avg_temp_nasa"],
        rainfall_mm_nasa=row["rainfall_mm_nasa"],
        ndvi_by_month={m: row[f"ndvi_{m:02d}"] for m in (4, 5, 6, 7, 8, 9, 10)},
    )

    with torch.no_grad():
        served_pred = served.model(inputs, mask).numpy()
        raw_pred = raw_model(inputs, mask).numpy()

    # atol=1e-5 : on tolere une toute petite difference numerique (arrondis de calcul),
    # mais pas un vrai ecart de prediction.
    assert np.allclose(served_pred, raw_pred, atol=1e-5)


def test_preprocessing_matches_training_representation(served_model):
    """Tache 6, Partie A.3 : coherence entrainement/inference -- le meme exemple produit la
    meme representation (tenseurs) via le prepro d'inference et via le Dataset d'entrainement."""
    served = served_model
    model_dir = Path("models") / VARIANT
    county_vocab = json.loads((model_dir / "county_vocab.json").read_text(encoding="utf-8"))
    norm_stats_path = Path("data/processed/normalization_stats.json")

    ds = MultimodalDataset("data/processed/test.csv", norm_stats_path, county_vocab, served.model_cfg["modalities"])
    dataset_batch = collate_fn([ds[0]])  # on prend le premier exemple, comme un "batch" de taille 1

    row = _first_test_row()
    inputs, mask, modalities_used, missing = preprocess_request(
        served,
        fips=row["fips"],
        avg_temp_nasa=row["avg_temp_nasa"],
        rainfall_mm_nasa=row["rainfall_mm_nasa"],
        ndvi_by_month={m: row[f"ndvi_{m:02d}"] for m in (4, 5, 6, 7, 8, 9, 10)},
    )

    for modality in served.model_cfg["modalities"]:
        assert torch.equal(inputs[modality], dataset_batch["inputs"][modality])
        assert torch.equal(mask[modality], dataset_batch["mask"][modality])
    assert missing == []
    assert set(modalities_used) == set(served.model_cfg["modalities"])


def test_preprocessing_handles_missing_modality(served_model):
    """Le prepro d'inference doit gerer un NDVI absent de la meme facon que le pipeline
    d'entrainement gere une modalite manquante : masque a 0, modalite listee comme "manquante"."""
    served = served_model
    inputs, mask, modalities_used, missing = preprocess_request(
        served, fips="19131", avg_temp_nasa=11.0, rainfall_mm_nasa=700.0, ndvi_by_month=None,
    )
    if "ndvi" in served.model_cfg["modalities"]:
        assert mask["ndvi"].item() == 0.0
        assert "ndvi" in missing
        assert "ndvi" not in modalities_used
    if "weather" in served.model_cfg["modalities"]:
        assert mask["weather"].item() == 1.0
        assert "weather" in modalities_used


def test_preprocessing_handles_missing_weather(served_model):
    """Meme verification que ci-dessus, mais en masquant la meteo cette fois (modalite
    differente, pour s'assurer que le masquage n'est pas code en dur pour une seule modalite)."""
    served = served_model
    inputs, mask, modalities_used, missing = preprocess_request(
        served, fips="19131", avg_temp_nasa=None, rainfall_mm_nasa=None,
        ndvi_by_month={4: 0.4, 5: 0.5, 6: 0.5, 7: 0.4, 8: 0.5, 9: 0.4, 10: 0.5},
    )
    if "weather" in served.model_cfg["modalities"]:
        assert mask["weather"].item() == 0.0
        assert "weather" in missing
