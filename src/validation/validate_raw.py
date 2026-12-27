"""Etape du pipeline qui verifie que les 3 modalites brutes respectent leur schema.

C'est le "controle qualite" principal : si une donnee est invalide (ex. temperature
aberrante, code fips de mauvaise longueur), cette etape leve une exception et arrete
le pipeline, plutot que de laisser des donnees invalides continuer vers les etapes
suivantes (nettoyage, fusion, entrainement...).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from pandera.errors import SchemaErrors

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.config import load_params, resolve_ndvi_path
from src.common.logging_utils import get_logger
from src.common.stats_report import write_stage_report
from src.validation.schemas import build_ndvi_schema, build_weather_schema, build_yield_raw_schema

STAGE = "validate_raw"


def _validate_one(df: pd.DataFrame, schema, name: str, logger) -> list[str]:
    """Valide un seul DataFrame contre son schema. lazy=True fait en sorte que
    Pandera collecte TOUTES les violations trouvees (pas seulement la premiere),
    ce qui est plus utile pour comprendre d'un coup tout ce qui ne va pas."""
    try:
        schema.validate(df, lazy=True)
        logger.info("Schema OK : %s (%d lignes).", name, len(df))
        return []
    except SchemaErrors as exc:
        failures = exc.failure_cases
        logger.error(
            "Schema INVALIDE pour %s : %d violations.\n%s",
            name, len(failures), failures.to_string(max_rows=20),
        )
        return [f"{name}: {row['column']} - {row['check']}" for _, row in failures.iterrows()]


def run(config_path: str = "configs/params.yaml") -> None:
    """Point d'entree de l'etape : valide les 3 modalites brutes et arrete le pipeline
    (en levant une ValueError) si au moins une violation de schema est trouvee."""
    params = load_params(config_path)
    logger = get_logger(STAGE, params)

    df_yield = pd.read_csv(params["paths"]["yield_csv"])
    df_weather = pd.read_csv(params["paths"]["weather_csv"])

    # Le chemin du NDVI depend de la derniere execution reelle d'ingest_ndvi (reel
    # ou simule) -- voir resolve_ndvi_path dans src/common/config.py.
    ndvi_path = resolve_ndvi_path(params)
    df_ndvi = pd.read_csv(ndvi_path)

    all_failures: list[str] = []
    all_failures += _validate_one(df_yield, build_yield_raw_schema(params), "yield", logger)
    all_failures += _validate_one(df_weather, build_weather_schema(params), "weather", logger)
    all_failures += _validate_one(df_ndvi, build_ndvi_schema(params), "ndvi", logger)

    n_in = len(df_yield) + len(df_weather) + len(df_ndvi)
    write_stage_report(
        params["paths"]["reports_dir"],
        STAGE,
        n_in=n_in,
        n_out=n_in - len(all_failures),
        extra={"n_failures": len(all_failures), "failures": all_failures[:50]},
    )

    if all_failures:
        # On arrete volontairement le pipeline ici : mieux vaut echouer tot et
        # clairement que de laisser des donnees invalides avancer silencieusement.
        raise ValueError(
            f"Validation des donnees brutes echouee : {len(all_failures)} violation(s) de schema. "
            "Voir reports/validate_raw_stats.json et les logs pour le detail."
        )
    logger.info("Toutes les modalites brutes respectent leur schema.")


if __name__ == "__main__":
    run()
