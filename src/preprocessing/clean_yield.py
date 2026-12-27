"""Nettoyage du rendement brut : retire les pseudo-comtes, les doublons, et les
lignes avec des valeurs manquantes, avant que le rendement soit fusionne avec la
meteo et le NDVI.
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

REQUIRED_COLUMNS = ["fips", "year", "yield_bu_ac"]

# USDA NASS agrege parfois plusieurs petits comtes supprimes (secret statistique) sous une
# pseudo-entite "OTHER (COMBINED) COUNTIES" : ce n'est pas un vrai comte geographique, donc
# pas de geometrie/NDVI possible pour lui -- on l'exclut explicitement (plutot que de le
# laisser silencieusement echouer plus tard a l'alignement).
AGGREGATE_COUNTY_MARKERS = ["OTHER", "COMBINED"]


def _is_real_county(county_name) -> bool:
    """Renvoie False si le nom du comte contient un des marqueurs d'agregation
    (ex. "OTHER (COMBINED) COUNTIES"), True sinon (y compris si le nom est absent)."""
    if not isinstance(county_name, str):
        return True
    name_upper = county_name.upper()
    return not any(marker in name_upper for marker in AGGREGATE_COUNTY_MARKERS)


def clean_yield(df: pd.DataFrame, params: dict, logger) -> tuple[pd.DataFrame, dict]:
    """Applique les etapes de nettoyage dans l'ordre : retrait des pseudo-comtes,
    suppression des doublons (meme comte/annee en double), puis des lignes avec
    une valeur manquante sur une colonne essentielle. Renvoie le DataFrame nettoye
    et un petit resume des operations effectuees."""
    thr = params["quality_thresholds"]
    n_in = len(df)

    # On ne garde que les colonnes necessaires a la suite du pipeline.
    df = df[[c for c in df.columns if c in REQUIRED_COLUMNS or c == "county_name"]]

    if "county_name" in df.columns:
        n_before_aggregate_filter = len(df)
        df = df[df["county_name"].apply(_is_real_county)]
        n_aggregate_removed = n_before_aggregate_filter - len(df)
        if n_aggregate_removed:
            logger.warning(
                "%d ligne(s) 'comte combine/supprime' (ex. OTHER (COMBINED) COUNTIES) retiree(s) "
                "-- ce ne sont pas de vrais comtes geographiques, aucun NDVI possible pour eux.",
                n_aggregate_removed,
            )

    n_before_dedup = len(df)
    # Un meme comte/annee ne doit apparaitre qu'une seule fois : si l'API renvoie
    # un doublon exact, on ne garde que la premiere occurrence.
    df = df.drop_duplicates(subset=["fips", "year"])
    n_duplicates = n_before_dedup - len(df)
    duplicate_ratio = n_duplicates / n_before_dedup if n_before_dedup else 0.0
    logger.info("Doublons (fips, year) supprimes : %d (%.2f%%)", n_duplicates, duplicate_ratio * 100)

    missing_ratio = df[REQUIRED_COLUMNS].isna().any(axis=1).mean() if len(df) else 0.0
    logger.info("Taux de lignes avec au moins une valeur manquante : %.2f%%", missing_ratio * 100)
    if missing_ratio > thr["max_missing_ratio"]:
        # On signale le depassement du seuil mais on continue quand meme (le seuil
        # declenche une alerte, pas un arret du pipeline -- c'est le test de qualite
        # dedie qui, lui, ferait echouer la CI si c'est vraiment trop eleve).
        logger.warning(
            "Taux de valeurs manquantes (%.2f%%) au-dessus du seuil configure (%.2f%%) -> suppression des lignes concernees.",
            missing_ratio * 100, thr["max_missing_ratio"] * 100,
        )
    df = df.dropna(subset=REQUIRED_COLUMNS)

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
    """Point d'entree de l'etape : lit le rendement brut, le nettoie, sauvegarde le
    resultat dans data/interim/, et ecrit un rapport de statistiques."""
    params = load_params(config_path)
    logger = get_logger(STAGE, params)

    df = pd.read_csv(params["paths"]["yield_csv"], dtype={"fips": str})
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
