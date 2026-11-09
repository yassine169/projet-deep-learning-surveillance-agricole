"""Alignement des 3 modalites par cle (country, year), avec comptage explicite
des cles perdues de chaque cote.

C'est ce comptage qui manquait dans le notebook Tache 2 et qui laissait
disparaitre "United States of America" sans aucun message lors de la fusion
(voir docs/DATA_CARD.md). Ici, toute perte de cle est loggee ET enregistree
dans reports/align_stats.json - plus aucune perte ne peut passer inapercue.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.config import load_params
from src.common.logging_utils import get_logger
from src.common.stats_report import write_stage_report

STAGE = "align"
JOIN_KEYS = ["country", "year"]


def _keys(df: pd.DataFrame) -> set[tuple]:
    return set(map(tuple, df[JOIN_KEYS].drop_duplicates().values.tolist()))


def align_modalities(
    df_yield: pd.DataFrame, df_weather: pd.DataFrame, df_ndvi: pd.DataFrame, logger
) -> tuple[pd.DataFrame, dict]:
    keys_yield = _keys(df_yield)
    keys_weather = _keys(df_weather)
    keys_ndvi = _keys(df_ndvi)

    common_keys = keys_yield & keys_weather & keys_ndvi
    lost_from_yield = keys_yield - common_keys
    lost_from_weather = keys_weather - common_keys
    lost_from_ndvi = keys_ndvi - common_keys

    for name, lost in [
        ("rendement", lost_from_yield),
        ("meteo", lost_from_weather),
        ("ndvi", lost_from_ndvi),
    ]:
        if lost:
            logger.warning(
                "%d cle(s) (country, year) de '%s' n'ont pas de correspondance dans les 2 autres "
                "modalites et seront exclues de la fusion : %s",
                len(lost), name, sorted(lost),
            )

    df_merged = df_yield.merge(df_weather, on=JOIN_KEYS, how="inner")
    df_merged = df_merged.merge(df_ndvi, on=JOIN_KEYS, how="inner")

    coverage = {
        "n_keys_yield": len(keys_yield),
        "n_keys_weather": len(keys_weather),
        "n_keys_ndvi": len(keys_ndvi),
        "n_keys_common": len(common_keys),
        "keys_lost_from_yield": sorted(str(k) for k in lost_from_yield),
        "keys_lost_from_weather": sorted(str(k) for k in lost_from_weather),
        "keys_lost_from_ndvi": sorted(str(k) for k in lost_from_ndvi),
    }
    return df_merged, coverage


def run(config_path: str = "configs/params.yaml") -> pd.DataFrame:
    params = load_params(config_path)
    logger = get_logger(__name__, params)

    df_yield = pd.read_csv(Path(params["paths"]["interim_dir"]) / "yield_clean.csv")

    ndvi_path = Path(params["paths"]["ndvi_csv"])
    if params["ndvi"]["source"] == "real" and Path(params["paths"]["ndvi_real_csv"]).exists():
        ndvi_path = Path(params["paths"]["ndvi_real_csv"])

    df_weather = pd.read_csv(params["paths"]["weather_csv"])
    df_ndvi = pd.read_csv(ndvi_path)

    n_in = len(df_yield)
    df_merged, coverage = align_modalities(df_yield, df_weather, df_ndvi, logger)
    n_out = len(df_merged)

    logger.info(
        "Fusion terminee : %d lignes (rendement seul: %d lignes, %d cles communes sur %d/%d/%d).",
        n_out, n_in, coverage["n_keys_common"],
        coverage["n_keys_yield"], coverage["n_keys_weather"], coverage["n_keys_ndvi"],
    )

    out_path = Path(params["paths"]["merged_csv"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_merged.to_csv(out_path, index=False)

    write_stage_report(params["paths"]["reports_dir"], STAGE, n_in=n_in, n_out=n_out, extra=coverage)
    return df_merged


if __name__ == "__main__":
    run()
