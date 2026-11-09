"""Ingestion du rendement agricole (Kaggle "Crop Yield Prediction Dataset").

Refactor de la cellule 4 du notebook Tache2_Collecte_Donnees.ipynb : le chemin et
le slug Kaggle viennent de configs/params.yaml, plus rien n'est code en dur.

Ajout par rapport au notebook : on vérifie, dès l'ingestion, quels pays
configurés dans params.yaml existent réellement dans la colonne "Area" du
Kaggle, et on logge explicitement ceux qui manquent. C'est ce contrôle qui
manquait et qui laissait disparaître "United States of America" en silence
lors de la fusion (voir docs/DATA_CARD.md).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # pour `python src/ingestion/...`

from src.common.config import load_params
from src.common.logging_utils import get_logger
from src.common.stats_report import write_stage_report

STAGE = "ingest_yield"


def ensure_yield_csv(params: dict) -> Path:
    """Garantit la presence du CSV Kaggle ; tente un telechargement si absent."""
    logger = get_logger(__name__, params)
    csv_path = Path(params["paths"]["yield_csv"])

    if csv_path.exists():
        logger.info("Fichier deja present : %s", csv_path)
        return csv_path

    logger.info("Fichier absent (%s), tentative de telechargement via l'API Kaggle...", csv_path)
    try:
        import kaggle

        kaggle.api.authenticate()
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        kaggle.api.dataset_download_files(
            params["kaggle"]["dataset_slug"],
            path=str(csv_path.parent),
            unzip=True,
        )
        logger.info("Telechargement Kaggle reussi.")
    except Exception as exc:  # pragma: no cover - depend des identifiants locaux
        logger.error(
            "Telechargement automatique impossible (%s). "
            "Place manuellement le CSV Kaggle '%s' dans '%s', ou configure "
            "KAGGLE_USERNAME/KAGGLE_KEY dans .env.",
            exc,
            params["kaggle"]["dataset_slug"],
            csv_path.parent,
        )
        raise FileNotFoundError(f"Fichier Kaggle introuvable et non telechargeable : {csv_path}") from exc

    if not csv_path.exists():
        raise FileNotFoundError(f"Le telechargement Kaggle n'a pas produit le fichier attendu : {csv_path}")
    return csv_path


def check_country_coverage(df: pd.DataFrame, params: dict, logger) -> dict:
    """Verifie que chaque pays configure existe dans la colonne Area du Kaggle.

    C'est le controle qui aurait attrape le bug "United States of America"
    silencieusement perdu lors de la fusion dans le notebook de la Tache 2.
    """
    kaggle_countries = set(df["Area"].unique())
    configured_countries = set(params["countries"].keys())

    matched = sorted(configured_countries & kaggle_countries)
    missing = sorted(configured_countries - kaggle_countries)

    if missing:
        logger.warning(
            "%d pays configures dans params.yaml sont ABSENTS du Kaggle (colonne 'Area') "
            "et seront donc perdus lors de la fusion : %s",
            len(missing),
            missing,
        )
    else:
        logger.info("Tous les pays configures (%s) sont presents dans le Kaggle.", sorted(configured_countries))

    return {"countries_matched": matched, "countries_missing": missing}


def run(config_path: str = "configs/params.yaml") -> pd.DataFrame:
    params = load_params(config_path)
    logger = get_logger(__name__, params)

    csv_path = ensure_yield_csv(params)
    df = pd.read_csv(csv_path)
    logger.info("Rendement charge : %d lignes, %d colonnes.", df.shape[0], df.shape[1])

    coverage = check_country_coverage(df, params, logger)

    write_stage_report(
        params["paths"]["reports_dir"],
        STAGE,
        n_in=df.shape[0],
        n_out=df.shape[0],
        extra={
            "n_countries_total_kaggle": int(df["Area"].nunique()),
            "n_crops": int(df["Item"].nunique()) if "Item" in df.columns else None,
            **coverage,
        },
    )
    return df


if __name__ == "__main__":
    run()
