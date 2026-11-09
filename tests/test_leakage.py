"""Tests d'absence de fuite entre train/val/test.

Rappel du risque : un meme (country, year, crop) peut apparaitre jusqu'a 19
fois dans ce dataset (Kaggle "Crop Yield Prediction") avec des valeurs tres
proches. Un split aleatoire ligne a ligne mettrait des lignes quasi
identiques en train ET en test. On decoupe donc par annee.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.preprocessing.split import compute_normalization_stats, split_by_year


def test_no_year_overlap_between_splits(df_train, df_val, df_test):
    years_train = set(df_train["year"].unique())
    years_val = set(df_val["year"].unique())
    years_test = set(df_test["year"].unique())

    assert not (years_train & years_val), f"Annees communes train/val : {years_train & years_val}"
    assert not (years_train & years_test), f"Annees communes train/test : {years_train & years_test}"
    assert not (years_val & years_test), f"Annees communes val/test : {years_val & years_test}"


def test_split_by_year_raises_on_overlapping_config():
    df = pd.DataFrame({"year": [2008, 2009, 2010], "country": ["France"] * 3})
    bad_params = {
        "split": {
            "strategy": "by_year",
            "train_years": [2008, 2009],
            "val_years": [2009],  # chevauchement volontaire avec train
            "test_years": [2010],
        }
    }
    import logging

    try:
        split_by_year(df, bad_params, logging.getLogger("test"))
        assert False, "Un chevauchement d'annees entre splits aurait du lever une erreur."
    except ValueError as exc:
        assert "2009" in str(exc)


def test_normalization_stats_file_exists_and_is_train_only(params, df_train):
    stats_path = Path(params["paths"]["processed_dir"]) / "normalization_stats.json"
    assert stats_path.exists(), "normalization_stats.json devrait etre genere par src.preprocessing.split"

    saved_stats = json.loads(stats_path.read_text(encoding="utf-8"))
    recomputed_from_train = compute_normalization_stats(df_train, list(saved_stats.keys()))

    for col, stats in saved_stats.items():
        assert abs(stats["mean"] - recomputed_from_train[col]["mean"]) < 1e-9, (
            f"La moyenne sauvegardee pour '{col}' ne correspond pas a une moyenne calculee sur le train seul "
            "-> risque de fuite si val/test ont ete inclus dans le calcul."
        )


def test_same_country_year_crop_not_split_across_sets(df_train, df_val, df_test):
    """Verifie concretement qu'aucun triplet (country, year, crop) - source de quasi-doublons
    dans ce Kaggle - ne se retrouve a la fois dans train et dans val/test."""
    key_cols = ["country", "year", "crop"]
    keys_train = set(map(tuple, df_train[key_cols].values.tolist()))
    keys_val = set(map(tuple, df_val[key_cols].values.tolist()))
    keys_test = set(map(tuple, df_test[key_cols].values.tolist()))

    assert not (keys_train & keys_val), "Des triplets (pays, annee, culture) sont partages entre train et val."
    assert not (keys_train & keys_test), "Des triplets (pays, annee, culture) sont partages entre train et test."
