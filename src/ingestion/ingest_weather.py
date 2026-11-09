"""Ingestion meteo (NASA POWER), refactor de la fonction du notebook Tache 2.

Ajouts demandes par rapport au notebook : nouvelles tentatives avec attente
croissante (retry/backoff), cache local des reponses (ne rappelle pas l'API si
le resultat existe deja sur disque), pause entre les appels, et gestion
explicite de la valeur sentinelle -999 de NASA POWER. Tout est parametre par
configs/params.yaml (aucun pays/annee/seuil code en dur).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.config import get_years, load_params
from src.common.logging_utils import get_logger
from src.common.stats_report import write_stage_report

STAGE = "ingest_weather"
NASA_POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"


def _cache_path(cache_dir: Path, country: str, year: int) -> Path:
    safe_country = country.replace(" ", "_")
    return cache_dir / f"weather_{safe_country}_{year}.json"


def aggregate_weather_values(temp_by_day: dict, rain_by_day: dict, missing_value: float) -> dict:
    """Agregation pure (testable sans reseau) : filtre -999 puis moyenne/somme.

    Leve ValueError si une des deux series est entierement manquante.
    """
    temp_values = [v for v in temp_by_day.values() if v != missing_value]
    rain_values = [v for v in rain_by_day.values() if v != missing_value]

    if not temp_values or not rain_values:
        raise ValueError(f"Toutes les valeurs sont manquantes (={missing_value})")

    return {
        "avg_temp_nasa": float(np.mean(temp_values)),
        "rainfall_mm_nasa": float(np.sum(rain_values)),
        "n_missing_days_temp": int(len(temp_by_day) - len(temp_values)),
        "n_missing_days_rain": int(len(rain_by_day) - len(rain_values)),
    }


def fetch_nasa_power_yearly(lat: float, lon: float, year: int, params: dict, logger) -> dict:
    """Appelle NASA POWER avec cache local + retry/backoff ; filtre la valeur -999."""
    weather_cfg = params["weather"]
    cache_dir = Path(params["paths"]["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = _cache_path(cache_dir, f"{lat}_{lon}", year)

    if cache_file.exists():
        logger.debug("Cache meteo trouve : %s", cache_file)
        with cache_file.open("r", encoding="utf-8") as f:
            return json.load(f)

    request_params = {
        "parameters": weather_cfg["parameters"],
        "community": weather_cfg["community"],
        "longitude": lon,
        "latitude": lat,
        "start": f"{year}0101",
        "end": f"{year}1231",
        "format": "JSON",
    }

    missing_value = weather_cfg["missing_value"]
    max_retries = weather_cfg["max_retries"]
    backoff_base = weather_cfg["backoff_base_s"]

    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            response = requests.get(
                NASA_POWER_URL, params=request_params, timeout=weather_cfg["request_timeout_s"]
            )
            response.raise_for_status()
            data = response.json()["properties"]["parameter"]

            result = aggregate_weather_values(data["T2M"], data["PRECTOTCORR"], missing_value)
            with cache_file.open("w", encoding="utf-8") as f:
                json.dump(result, f)
            return result

        except Exception as exc:  # retry avec attente croissante
            last_exc = exc
            wait_s = backoff_base * (2 ** (attempt - 1))
            logger.warning(
                "Echec NASA POWER (tentative %d/%d) lat=%s lon=%s annee=%s : %s -> nouvel essai dans %.1fs",
                attempt, max_retries, lat, lon, year, exc, wait_s,
            )
            time.sleep(wait_s)

    raise RuntimeError(f"Echec definitif NASA POWER apres {max_retries} tentatives") from last_exc


def run(config_path: str = "configs/params.yaml") -> pd.DataFrame:
    params = load_params(config_path)
    logger = get_logger(__name__, params)

    years = get_years(params)
    countries = params["countries"]
    pause_s = params["weather"]["pause_between_calls_s"]

    records = []
    n_errors = 0
    for country, (lat, lon) in countries.items():
        for year in years:
            try:
                stats = fetch_nasa_power_yearly(lat, lon, year, params, logger)
                stats["country"] = country
                stats["year"] = year
                records.append(stats)
            except Exception as exc:
                n_errors += 1
                logger.error("Abandon pour %s/%s apres echecs repetes : %s", country, year, exc)
            time.sleep(pause_s)

    df_weather = pd.DataFrame(records)
    out_path = Path(params["paths"]["weather_csv"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_weather.to_csv(out_path, index=False)
    logger.info("Meteo sauvegardee : %s (%d lignes, %d echecs)", out_path, len(df_weather), n_errors)

    n_expected = len(countries) * len(years)
    write_stage_report(
        params["paths"]["reports_dir"],
        STAGE,
        n_in=n_expected,
        n_out=len(df_weather),
        extra={"n_errors": n_errors, "countries": list(countries.keys()), "years": years},
    )
    return df_weather


if __name__ == "__main__":
    run()
