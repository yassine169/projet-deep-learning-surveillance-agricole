from __future__ import annotations

import ast
import json
from pathlib import Path

import pandas as pd

from src.alignment.align import align_modalities
from src.common.logging_utils import get_logger


def test_every_row_has_yield_and_weather(df_merged):
    required_cols = ["yield_bu_ac", "avg_temp_nasa", "rainfall_mm_nasa"]
    for col in required_cols:
        assert df_merged[col].notna().all(), f"Colonne '{col}' contient des valeurs manquantes apres fusion."


def test_no_key_silently_lost_for_configured_ndvi(df_yield_clean, df_weather, df_ndvi, params):
    logger = get_logger(__name__, params)
    df_merged_check, coverage = align_modalities(df_yield_clean, df_weather, df_ndvi, logger)

    keys_ndvi = set(map(tuple, df_ndvi[["fips", "year"]].drop_duplicates().values.tolist()))
    keys_merged = set(map(tuple, df_merged_check[["fips", "year"]].drop_duplicates().values.tolist()))
    lost_ndvi_keys = {ast.literal_eval(k) for k in coverage["keys_lost_from_ndvi"]}

    for key in keys_ndvi:
        assert key in keys_merged or key in lost_ndvi_keys, (
            f"Cle NDVI {key} a disparu sans etre comptee dans keys_lost_from_ndvi !"
        )


def test_align_report_was_written_with_full_coverage_accounting(params):
    report_path = Path(params["paths"]["reports_dir"]) / "align_stats.json"
    assert report_path.exists(), "Le rapport d'alignement n'a pas ete genere (lancer src.alignment.align)."
    report = json.loads(report_path.read_text(encoding="utf-8"))
    for key in ["keys_lost_from_yield", "keys_lost_from_ndvi", "n_keys_common", "years_missing_weather"]:
        assert key in report, f"Le rapport d'alignement devrait toujours exposer '{key}'."


def test_configured_fips_without_ndvi_would_be_flagged():
    df_yield = pd.DataFrame({"fips": ["19900", "19999"], "year": [2019, 2019], "yield_bu_ac": [170.0, 180.0]})
    df_weather = pd.DataFrame(
        {"year": [2019], "avg_temp_nasa": [15.0], "rainfall_mm_nasa": [800.0]}
    )
    df_ndvi = pd.DataFrame({"fips": ["19900"], "year": [2019], "ndvi_07": [0.6]})

    import logging

    logger = logging.getLogger("test_regression")
    df_merged, coverage = align_modalities(df_yield, df_weather, df_ndvi, logger)

    # "19999" n'a pas de ligne NDVI du tout : la cle manque donc cote "yield" une fois
    # l'intersection calculee, pas cote "ndvi" (qui ne l'a jamais eue).
    assert ("19999", 2019) in {ast.literal_eval(k) for k in coverage["keys_lost_from_yield"]}
    assert "19999" not in df_merged["fips"].values
