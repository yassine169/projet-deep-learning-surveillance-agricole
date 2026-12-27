"""Collecte du rendement du mais (yield_bu_ac) par comte et par annee.

Deux modes possibles, choisis par configs/params.yaml (yield.source) :
- "real" : on interroge la vraie API USDA NASS QuickStats.
- autre valeur : on genere des donnees simulees (utile pour la CI, sans cle d'API).
Si le mode reel echoue (ex. cle manquante, API indisponible), on bascule automatiquement
sur le mode simule plutot que de faire planter tout le pipeline.
"""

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
    """Transforme (graine de base, comte, annee) en un nombre entier deterministe.

    On s'en sert comme graine pour numpy : ca garantit que le "faux" rendement genere
    pour un comte/une annee donnee est toujours le meme a chaque execution (reproductible),
    sans avoir a stocker ces valeurs quelque part.
    """
    key = f"{base_seed}:{fips}:{year}".encode()
    return int(hashlib.sha256(key).hexdigest()[:8], 16)


def simulate_yield(params: dict, logger) -> pd.DataFrame:
    """Genere un rendement fictif (loi normale bornee) pour chaque comte/annee demande.

    Utilise quand on n'a pas (ou ne veut pas utiliser) la vraie cle d'API USDA NASS,
    par exemple en integration continue.
    """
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
            # On tire une valeur aleatoire autour d'une moyenne realiste, puis on la
            # borne (clip) pour eviter des rendements absurdes (negatifs, par exemple).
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
    """Interroge la vraie API USDA NASS QuickStats et renvoie le rendement reel du mais
    pour les comtes de l'Etat/annees configures."""
    nass_key = os.environ.get("NASS_KEY")
    if not nass_key:
        # Message d'erreur explicite : dit exactement quoi faire pour corriger le probleme.
        raise RuntimeError(
            "NASS_KEY absente de l'environnement (.env) - impossible d'appeler l'API USDA NASS QuickStats. "
            "Cree une cle sur https://quickstats.nass.usda.gov/api puis renseigne NASS_KEY dans .env."
        )

    cfg = params["usda_nass"]
    region = params["region"]
    years = get_years(params)

    # Parametres de la requete HTTP envoyee a l'API (filtre par culture, type de
    # statistique, niveau geographique, Etat, plage d'annees).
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
    # L'API renvoie plusieurs types de mesures pour le meme comte (surface, rendement,
    # production...) : on ne garde que la ligne qui correspond exactement au rendement.
    df = df[df["short_desc"] == cfg["short_desc"]]
    # Le code FIPS officiel (identifiant du comte) est la concatenation du code de
    # l'Etat (2 chiffres) et du code du comte (3 chiffres), chacun complete par des
    # zeros a gauche si besoin (ex. "19" + "001" = "19001").
    df["fips"] = (df["state_fips_code"].astype(str).str.zfill(2) + df["county_code"].astype(str).str.zfill(3))
    df["year"] = df["year"].astype(int)
    # Les valeurs renvoyees par l'API contiennent des virgules de separateur de
    # milliers (ex. "1,234") : on les retire avant de convertir en nombre.
    df["yield_bu_ac"] = pd.to_numeric(df["Value"].str.replace(",", "", regex=False), errors="coerce")
    df = df.rename(columns={"county_name": "county_name"})

    keep_cols = [c for c in ["fips", "county_name", "year", "yield_bu_ac"] if c in df.columns]
    df = df[keep_cols].dropna(subset=["yield_bu_ac"])
    df = df[df["year"].isin(years)]
    return df.reset_index(drop=True)


def run(config_path: str = "configs/params.yaml") -> pd.DataFrame:
    """Point d'entree de l'etape : collecte le rendement (reel ou simule selon la
    config), le sauvegarde en CSV, et ecrit un rapport de statistiques."""
    params = load_params(config_path)
    logger = get_logger(STAGE, params)

    source = params["yield"]["source"]
    if source == "real":
        try:
            df = fetch_real_yield(params, logger)
            logger.info("Rendement USDA NASS (reel) recupere : %d lignes.", len(df))
        except Exception as exc:
            # Si la collecte reelle echoue (pas de cle, API en panne...), on ne bloque
            # pas tout le pipeline : on retombe sur des donnees simulees a la place.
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
