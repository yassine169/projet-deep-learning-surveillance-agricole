"""Validation des 3 modalites brutes avec Pandera.

Si un schema est viole, le pipeline s'arrete (exception levee) : c'est le
controle qualite continu demande par l'enonce ("le pipeline s'arrete si un
controle critique echoue").
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from pandera.errors import SchemaErrors

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.config import load_params
from src.common.logging_utils import get_logger
from src.common.stats_report import write_stage_report
from src.validation.schemas import build_ndvi_schema, build_weather_schema, build_yield_raw_schema

STAGE = "validate_raw"


def _validate_one(df: pd.DataFrame, schema, name: str, logger) -> list[str]:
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
    params = load_params(config_path)
    logger = get_logger(__name__, params)

    df_yield = pd.read_csv(params["paths"]["yield_csv"])
    df_weather = pd.read_csv(params["paths"]["weather_csv"])

    ndvi_path = Path(params["paths"]["ndvi_csv"])
    if params["ndvi"]["source"] == "real" and Path(params["paths"]["ndvi_real_csv"]).exists():
        ndvi_path = Path(params["paths"]["ndvi_real_csv"])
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
        raise ValueError(
            f"Validation des donnees brutes echouee : {len(all_failures)} violation(s) de schema. "
            "Voir reports/validate_raw_stats.json et les logs pour le detail."
        )
    logger.info("Toutes les modalites brutes respectent leur schema.")


if __name__ == "__main__":
    run()
