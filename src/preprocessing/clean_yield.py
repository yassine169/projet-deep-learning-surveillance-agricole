"""Nettoyage du rendement agricole - refactor des cellules 9 du notebook Tache 2.

Renommage des colonnes, suppression des doublons et valeurs manquantes, avec
les seuils de tolerance definis dans configs/params.yaml (aucun seuil en dur).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.config import load_params
from src.common.logging_utils import get_logger
from src.common.stats_report import write_stage_report

STAGE = "clean_yield"

COLUMN_RENAME = {
    "Area": "country",
    "Item": "crop",
    "Year": "year",
    "hg/ha_yield": "yield_hg_ha",
    "average_rain_fall_mm_per_year": "rainfall_mm_kaggle",
    "pesticides_tonnes": "pesticides_tonnes",
    "avg_temp": "avg_temp_kaggle",
}


def clean_yield(df: pd.DataFrame, params: dict, logger) -> tuple[pd.DataFrame, dict]:
    """Fonction PURE (aucun effet de bord, n'ecrit aucun fichier) : renvoie le
    DataFrame nettoye et un dict de statistiques. C'est run() qui ecrit le
    rapport - garder cette fonction pure evite qu'un appel direct depuis un
    test unitaire (avec un DataFrame bidon) n'ecrase le vrai rapport
    reports/clean_yield_stats.json produit par le pipeline (bug rencontre et
    corrige a l'etape 8, voir docs/explications.md)."""
    thr = params["quality_thresholds"]
    n_in = len(df)

    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    df = df.rename(columns=COLUMN_RENAME)

    n_before_dedup = len(df)
    df = df.drop_duplicates()
    n_duplicates = n_before_dedup - len(df)
    duplicate_ratio = n_duplicates / n_before_dedup if n_before_dedup else 0.0
    logger.info("Doublons supprimes : %d (%.2f%%)", n_duplicates, duplicate_ratio * 100)

    missing_ratio = df.isna().any(axis=1).mean()
    logger.info("Taux de lignes avec au moins une valeur manquante : %.2f%%", missing_ratio * 100)
    if missing_ratio > thr["max_missing_ratio"]:
        logger.warning(
            "Taux de valeurs manquantes (%.2f%%) au-dessus du seuil configure (%.2f%%) -> suppression des lignes concernees.",
            missing_ratio * 100, thr["max_missing_ratio"] * 100,
        )
    df = df.dropna()

    # Restreindre aux pays reellement configures (coherence avec meteo/NDVI)
    configured_countries = list(params["countries"].keys())
    n_before_filter = len(df)
    df = df[df["country"].isin(configured_countries)]
    logger.info(
        "Filtrage sur les pays configures : %d -> %d lignes (pays retenus : %s)",
        n_before_filter, len(df), configured_countries,
    )

    n_out = len(df)
    logger.info("Nettoyage rendement termine : %d -> %d lignes.", n_in, n_out)

    stats = {
        "n_in": n_in,
        "n_out": n_out,
        "n_duplicates_removed": n_duplicates,
        "missing_rows_ratio": round(float(missing_ratio), 4),
    }
    return df, stats


def run(config_path: str = "configs/params.yaml") -> pd.DataFrame:
    params = load_params(config_path)
    logger = get_logger(__name__, params)

    df = pd.read_csv(params["paths"]["yield_csv"])
    df_clean, stats = clean_yield(df, params, logger)

    out_path = Path(params["paths"]["interim_dir"]) / "yield_clean.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(out_path, index=False)
    logger.info("Rendement nettoye sauvegarde : %s", out_path)

    write_stage_report(
        params["paths"]["reports_dir"],
        STAGE,
        n_in=stats["n_in"],
        n_out=stats["n_out"],
        extra={
            "n_duplicates_removed": stats["n_duplicates_removed"],
            "missing_rows_ratio": stats["missing_rows_ratio"],
        },
    )
    return df_clean


if __name__ == "__main__":
    run()
