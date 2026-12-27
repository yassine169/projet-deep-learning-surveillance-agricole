"""Collecte de la meteo (temperature moyenne, pluie cumulee) via l'API NASA POWER.

La meteo est calculee a l'echelle de l'Etat de l'Iowa (un seul point representatif),
pas comte par comte -- c'est une simplification assumee et documentee (voir
docs/DATA_CARD.md), contrairement au rendement et au NDVI qui sont bien par comte.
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


def _cache_path(cache_dir: Path, lat: float, lon: float, year: int) -> Path:
    """Nom du fichier de cache local pour un point et une annee donnes (evite de
    rappeler l'API si on a deja les donnees sur disque)."""
    return cache_dir / f"weather_{lat}_{lon}_{year}.json"


def aggregate_weather_values(temp_by_day: dict, rain_by_day: dict, missing_value: float) -> dict:
    """Transforme les valeurs journalieres (un chiffre par jour de l'annee) en deux
    chiffres resumes : temperature moyenne de l'annee, et pluie totale cumulee.

    NASA POWER utilise une valeur sentinelle (ex. -999) pour signaler un jour sans
    mesure : on l'exclut du calcul plutot que de la compter comme une vraie valeur.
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
    """Recupere (ou lit depuis le cache) la meteo d'une annee pour un point donne,
    avec plusieurs tentatives en cas d'echec reseau (backoff exponentiel)."""
    weather_cfg = params["weather"]
    cache_dir = Path(params["paths"]["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = _cache_path(cache_dir, lat, lon, year)

    if cache_file.exists():
        # Deja telecharge avant : on reutilise le fichier local, pas besoin de
        # rappeler l'API (plus rapide, et evite de la solliciter inutilement).
        logger.debug("Cache meteo trouve : %s", cache_file)
        with cache_file.open("r", encoding="utf-8") as f:
            return json.load(f)

    # Parametres de la requete : les variables demandees (temperature T2M, pluie
    # PRECTOTCORR), le point (latitude/longitude) et la periode (toute l'annee).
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
            # On sauvegarde le resultat dans le cache pour la prochaine fois.
            with cache_file.open("w", encoding="utf-8") as f:
                json.dump(result, f)
            return result

        except Exception as exc:
            last_exc = exc
            # Attente croissante entre deux tentatives (1s, puis 2s, puis 4s...) pour
            # laisser le temps a l'API de se retablir plutot que de la bombarder.
            wait_s = backoff_base * (2 ** (attempt - 1))
            logger.warning(
                "Echec NASA POWER (tentative %d/%d) lat=%s lon=%s annee=%s : %s -> nouvel essai dans %.1fs",
                attempt, max_retries, lat, lon, year, exc, wait_s,
            )
            time.sleep(wait_s)

    raise RuntimeError(f"Echec definitif NASA POWER apres {max_retries} tentatives") from last_exc


def run(config_path: str = "configs/params.yaml") -> pd.DataFrame:
    """Point d'entree de l'etape : collecte la meteo annee par annee, la sauvegarde
    en CSV, et ecrit un rapport de statistiques."""
    params = load_params(config_path)
    logger = get_logger(STAGE, params)

    years = get_years(params)
    lat, lon = params["region"]["fixture_centroid"]
    pause_s = params["weather"]["pause_between_calls_s"]

    logger.info(
        "Meteo calculee a l'echelle de l'Etat (un point representatif de l'Iowa, lat=%s lon=%s), "
        "pas par comte -- simplification assumee et documentee (docs/DATA_CARD.md).",
        lat, lon,
    )

    records = []
    n_errors = 0
    for year in years:
        try:
            stats = fetch_nasa_power_yearly(lat, lon, year, params, logger)
            stats["year"] = year
            records.append(stats)
        except Exception as exc:
            # Une annee en echec ne doit pas empecher de recuperer les autres.
            n_errors += 1
            logger.error("Abandon pour l'annee %s apres echecs repetes : %s", year, exc)
        # Petite pause entre deux appels pour respecter les limites de l'API (rate limit).
        time.sleep(pause_s)

    df_weather = pd.DataFrame(records)
    out_path = Path(params["paths"]["weather_csv"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_weather.to_csv(out_path, index=False)
    logger.info("Meteo sauvegardee : %s (%d lignes, %d echecs)", out_path, len(df_weather), n_errors)

    write_stage_report(
        params["paths"]["reports_dir"],
        STAGE,
        n_in=len(years),
        n_out=len(df_weather),
        extra={"n_errors": n_errors, "years": years},
    )
    return df_weather


if __name__ == "__main__":
    run()
