from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.config import get_years, load_params
from src.common.logging_utils import get_logger
from src.common.stats_report import write_stage_report

STAGE = "ingest_yield"


def _stable_seed(base_seed: int, fips: str, year: int) -> int:
    key = f"{base_seed}:{fips}:{year}".encode()
    return int(hashlib.sha256(key).hexdigest()[:8], 16)


def simulate_yield(params: dict, logger) -> pd.DataFrame:
    logger.warning(
        "RENDEMENT SIMULE (comtes fictifs, pas de vraies donnees USDA NASS) - "
        "voir configs/params.yaml: yield.source pour activer la collecte reelle "
        "(necessite NASS_KEY dans .env)."
    )
    cfg = params["yield"]["simulated"]
    base_seed = params["seed"]

    records = []
    for fips in params["region"]["fixture_fips"]:
        for year in get_years(params):
            rng = np.random.default_rng(_stable_seed(base_seed, fips, year))
            value = np.clip(rng.normal(loc=cfg["mean"], scale=cfg["std"]), cfg["clip_min"], cfg["clip_max"])
            records.append(
                {
                    "fips": fips,
                    "county_name": f"Comte_fictif_{fips}",
                    "year": year,
                    "yield_bu_ac": round(float(value), 2),
                }
            )
    return pd.DataFrame(records)


def fetch_real_yield(params: dict, logger) -> pd.DataFrame:
    nass_key = os.environ.get("NASS_KEY")
    if not nass_key:
        raise RuntimeError(
            "NASS_KEY absente de l'environnement (.env) - impossible d'appeler l'API USDA NASS QuickStats. "
            "Cree une cle sur https://quickstats.nass.usda.gov/api puis renseigne NASS_KEY dans .env."
        )

    cfg = params["usda_nass"]
    region = params["region"]
    years = get_years(params)

    request_params = {
        "key": nass_key,
        "commodity_desc": cfg["commodity_desc"],
        "statisticcat_desc": cfg["statisticcat_desc"],
        "agg_level_desc": cfg["agg_level_desc"],
        "state_alpha": region["state_alpha"],
        "year__GE": min(years),
        "year__LE": max(years),
        "format": "JSON",
    }

    response = requests.get(cfg["base_url"], params=request_params, timeout=cfg["request_timeout_s"])
    response.raise_for_status()
    payload = response.json().get("data", [])
    if not payload:
        raise RuntimeError("Reponse USDA NASS vide - verifie les parametres de la requete (region/annees).")

    df = pd.DataFrame(payload)
    df = df[df["short_desc"] == cfg["short_desc"]]
    df["fips"] = (df["state_fips_code"].astype(str).str.zfill(2) + df["county_code"].astype(str).str.zfill(3))
    df["year"] = df["year"].astype(int)
    df["yield_bu_ac"] = pd.to_numeric(df["Value"].str.replace(",", "", regex=False), errors="coerce")
    df = df.rename(columns={"county_name": "county_name"})

    keep_cols = [c for c in ["fips", "county_name", "year", "yield_bu_ac"] if c in df.columns]
    df = df[keep_cols].dropna(subset=["yield_bu_ac"])
    df = df[df["year"].isin(years)]
    return df.reset_index(drop=True)


def run(config_path: str = "configs/params.yaml") -> pd.DataFrame:
    params = load_params(config_path)
    logger = get_logger(STAGE, params)

    source = params["yield"]["source"]
    if source == "real":
        try:
            df = fetch_real_yield(params, logger)
            logger.info("Rendement USDA NASS (reel) recupere : %d lignes.", len(df))
        except Exception as exc:
            logger.error(
                "Collecte USDA NASS reelle impossible (%s) - bascule sur le mode simule pour ne pas bloquer "
                "le pipeline.",
                exc,
            )
            df = simulate_yield(params, logger)
            source = "simulated (fallback)"
    else:
        df = simulate_yield(params, logger)

    out_path = Path(params["paths"]["yield_csv"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info("Rendement (%s) sauvegarde : %s (%d lignes).", source, out_path, len(df))

    write_stage_report(
        params["paths"]["reports_dir"],
        STAGE,
        n_in=len(df),
        n_out=len(df),
        extra={"source": source, "n_counties": int(df["fips"].nunique()) if len(df) else 0},
    )
    return df


if __name__ == "__main__":
    run()
