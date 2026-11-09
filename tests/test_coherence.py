"""Tests de coherence inter-modalites : cles de jointure valides, aucune perte
non comptee. Ce fichier aurait attrape le bug "United States of America" perdu
silencieusement dans le notebook Tache 2 (voir docs/DATA_CARD.md et
docs/explications.md, etape 2/5)."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pandas as pd

from src.alignment.align import align_modalities
from src.common.logging_utils import get_logger


def test_every_row_has_all_three_modalities(df_merged):
    """Chaque ligne du dataset final doit avoir rendement + meteo + NDVI (pas de colonne vide)."""
    required_cols = ["yield_hg_ha", "avg_temp_nasa", "rainfall_mm_nasa", "ndvi_mean"]
    for col in required_cols:
        assert df_merged[col].notna().all(), f"Colonne '{col}' contient des valeurs manquantes apres fusion."


def test_no_key_silently_lost_for_configured_weather_ndvi(df_yield_clean, df_weather, df_ndvi, params):
    """Toute cle (country, year) presente en meteo ET en NDVI doit se retrouver dans la
    fusion finale, ou etre explicitement comptee comme perdue - jamais disparaitre sans trace.
    C'est le test qui aurait attrape le bug 'USA' : une cle meteo/NDVI sans correspondance
    cote rendement doit apparaitre dans keys_lost_from_yield, pas juste disparaitre."""
    logger = get_logger(__name__, params)
    df_merged_check, coverage = align_modalities(df_yield_clean, df_weather, df_ndvi, logger)

    keys_weather = set(map(tuple, df_weather[["country", "year"]].drop_duplicates().values.tolist()))
    keys_ndvi = set(map(tuple, df_ndvi[["country", "year"]].drop_duplicates().values.tolist()))
    keys_merged = set(map(tuple, df_merged_check[["country", "year"]].drop_duplicates().values.tolist()))

    lost_weather_keys = {ast.literal_eval(k) for k in coverage["keys_lost_from_weather"]}
    lost_ndvi_keys = {ast.literal_eval(k) for k in coverage["keys_lost_from_ndvi"]}

    for key in keys_weather:
        assert key in keys_merged or key in lost_weather_keys, (
            f"Cle meteo {key} a disparu sans etre comptee dans keys_lost_from_weather !"
        )
    for key in keys_ndvi:
        assert key in keys_merged or key in lost_ndvi_keys, (
            f"Cle NDVI {key} a disparu sans etre comptee dans keys_lost_from_ndvi !"
        )


def test_align_report_was_written_with_full_coverage_accounting(params):
    report_path = Path(params["paths"]["reports_dir"]) / "align_stats.json"
    assert report_path.exists(), "Le rapport d'alignement n'a pas ete genere (lancer src.alignment.align)."
    report = json.loads(report_path.read_text(encoding="utf-8"))
    for key in ["keys_lost_from_yield", "keys_lost_from_weather", "keys_lost_from_ndvi", "n_keys_common"]:
        assert key in report, f"Le rapport d'alignement devrait toujours exposer '{key}'."


def test_configured_country_without_any_source_would_be_flagged():
    """Regression directe du bug historique : un pays configure absent du Kaggle
    doit apparaitre dans keys_lost_from_weather/ndvi, jamais disparaitre sans message."""
    df_yield = pd.DataFrame(
        {"country": ["France"], "year": [2008], "crop": ["Wheat"], "yield_hg_ha": [30000]}
    )
    df_weather = pd.DataFrame(
        {
            "country": ["France", "Atlantis"],
            "year": [2008, 2008],
            "avg_temp_nasa": [10.0, 15.0],
            "rainfall_mm_nasa": [800.0, 500.0],
        }
    )
    df_ndvi = pd.DataFrame({"country": ["France", "Atlantis"], "year": [2008, 2008], "ndvi_mean": [0.5, 0.6]})

    import logging

    logger = logging.getLogger("test_regression")
    df_merged, coverage = align_modalities(df_yield, df_weather, df_ndvi, logger)

    assert ("Atlantis", 2008) in {ast.literal_eval(k) for k in coverage["keys_lost_from_weather"]}
    assert ("Atlantis", 2008) in {ast.literal_eval(k) for k in coverage["keys_lost_from_ndvi"]}
    assert "Atlantis" not in df_merged["country"].values
