from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.preprocessing.split import compute_normalization_stats, split_by_year


def test_no_fips_overlap_between_splits(df_train, df_val, df_test):
    fips_train = set(df_train["fips"].unique())
    fips_val = set(df_val["fips"].unique())
    fips_test = set(df_test["fips"].unique())

    assert not (fips_train & fips_val), f"Comtes communs train/val : {fips_train & fips_val}"
    assert not (fips_train & fips_test), f"Comtes communs train/test : {fips_train & fips_test}"
    assert not (fips_val & fips_test), f"Comtes communs val/test : {fips_val & fips_test}"


def test_split_by_year_raises_on_overlapping_config():
    df = pd.DataFrame({"year": [2019, 2020, 2021], "fips": ["19900"] * 3})
    bad_params = {
        "split": {
            "strategy": "by_year",
            "train_years": [2019, 2020],
            "val_years": [2020],
            "test_years": [2021],
        }
    }
    import logging

    try:
        split_by_year(df, bad_params, logging.getLogger("test"))
        assert False, "Un chevauchement d'annees entre splits aurait du lever une erreur."
    except ValueError as exc:
        assert "2020" in str(exc)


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


def test_same_fips_not_split_across_sets(df_train, df_val, df_test):
    keys_train = set(df_train["fips"].unique())
    keys_val = set(df_val["fips"].unique())
    keys_test = set(df_test["fips"].unique())

    assert not (keys_train & keys_val), "Des comtes sont partages entre train et val."
    assert not (keys_train & keys_test), "Des comtes sont partages entre train et test."
    assert not (keys_val & keys_test), "Des comtes sont partages entre val et test."
