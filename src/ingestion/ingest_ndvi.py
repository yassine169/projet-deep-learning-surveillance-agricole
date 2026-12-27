"""Collecte du NDVI (indice de vegetation satellite) par comte, mois et annee.

Deux modes comme pour le rendement :
- "real" : vraie collecte via Google Earth Engine (images Sentinel-2), moyenne par
  comte et masquee aux seules parcelles de mais (via la couche CDL "Cropland Data
  Layer").
- sinon : NDVI simule (bruit aleatoire), utile sans compte Earth Engine.
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.config import get_years, load_params
from src.common.logging_utils import get_logger
from src.common.stats_report import write_stage_report

STAGE = "ingest_ndvi"


def _month_col(month: int) -> str:
    """Nom de colonne pour le NDVI d'un mois donne (ex. 4 -> "ndvi_04")."""
    return f"ndvi_{month:02d}"


def _stable_seed(base_seed: int, fips: str, year: int, month: int) -> int:
    """Meme principe que pour le rendement simule : transforme (graine, comte, annee,
    mois) en un entier deterministe, pour que le NDVI simule soit reproductible."""
    key = f"{base_seed}:{fips}:{year}:{month}".encode()
    return int(hashlib.sha256(key).hexdigest()[:8], 16)


def resolve_target_fips(params: dict, logger) -> list[str]:
    """Comtes a couvrir par le NDVI simule : alignes sur le rendement deja collecte s'il
    existe (reel ou simule), sinon repli sur region.fixture_fips. Evite une fusion vide
    quand yield.source=real a deja tourne mais pas encore ndvi.source=real (voir
    docs/DATA_CARD.md)."""
    yield_path = Path(params["paths"]["yield_csv"])
    if yield_path.exists():
        try:
            df_yield = pd.read_csv(yield_path, dtype={"fips": str})
            fips_list = sorted(df_yield["fips"].dropna().unique().tolist())
            if fips_list:
                logger.info(
                    "NDVI simule aligne sur les %d comte(s) deja presents dans %s.",
                    len(fips_list), yield_path,
                )
                return fips_list
        except Exception as exc:
            logger.warning(
                "Impossible de lire %s pour aligner le NDVI simule (%s) - repli sur region.fixture_fips.",
                yield_path, exc,
            )
    return params["region"]["fixture_fips"]


def simulate_ndvi(params: dict, logger, target_fips: list[str] | None = None) -> pd.DataFrame:
    """Genere un NDVI fictif (bruit aleatoire borne) pour chaque comte/annee/mois demande."""
    logger.warning(
        "NDVI SIMULE (bruit aleatoire, pas une vraie mesure Sentinel-2) - "
        "voir configs/params.yaml: ndvi.source pour activer la collecte reelle "
        "(necessite un compte de service Google Earth Engine)."
    )
    cfg = params["ndvi"]["simulated"]
    months = params["ndvi"]["months"]
    base_seed = params["seed"]
    fips_list = target_fips if target_fips is not None else params["region"]["fixture_fips"]

    records = []
    for fips in fips_list:
        for year in get_years(params):
            row = {"fips": fips, "year": year}
            for month in months:
                rng = np.random.default_rng(_stable_seed(base_seed, fips, year, month))
                value = np.clip(rng.normal(loc=cfg["mean"], scale=cfg["std"]), cfg["clip_min"], cfg["clip_max"])
                row[_month_col(month)] = round(float(value), 3)
            records.append(row)
    return pd.DataFrame(records)


def _init_earth_engine(params: dict, logger):
    """Connecte la librairie Earth Engine avec un compte de service (pas un compte
    personnel) : les identifiants viennent du fichier .env, jamais ecrits dans le code."""
    import ee

    key_file = os.environ.get("GEE_SERVICE_ACCOUNT_KEY_FILE")
    account_email = os.environ.get("GEE_SERVICE_ACCOUNT_EMAIL")
    project = os.environ.get("GEE_PROJECT") or params["ndvi"]["real"]["gee_project"]

    if not key_file or not account_email:
        raise RuntimeError(
            "GEE_SERVICE_ACCOUNT_EMAIL / GEE_SERVICE_ACCOUNT_KEY_FILE absents de l'environnement (.env). "
            "Cree un compte de service Earth Engine (console Google Cloud) et renseigne ces deux variables."
        )
    if not Path(key_file).exists():
        raise FileNotFoundError(f"Fichier de cle de compte de service introuvable : {key_file}")

    credentials = ee.ServiceAccountCredentials(account_email, key_file)
    ee.Initialize(credentials, project=project)
    logger.info("Earth Engine initialise (projet=%s, compte de service=%s).", project, account_email)
    return ee


def collect_real_ndvi(params: dict, logger) -> pd.DataFrame:
    """Calcule le vrai NDVI mensuel par comte, cote serveur Earth Engine (pas en
    telechargeant les images -- trop lourd), pour toutes les annees configurees."""
    ee = _init_earth_engine(params, logger)
    cfg = params["ndvi"]["real"]
    region = params["region"]
    months = params["ndvi"]["months"]

    # Contours geographiques de tous les comtes de l'Etat concerne (ex. Iowa).
    counties = ee.FeatureCollection(region["counties_collection"]).filter(
        ee.Filter.eq("STATEFP", region["state_fips"])
    )
    cloud_classes = cfg["scl_cloud_classes"]

    def mask_clouds(img):
        """Retire les pixels marques comme nuages/ombres dans la bande qualite SCL
        de Sentinel-2, pour ne pas fausser le NDVI avec des pixels non fiables."""
        scl = img.select("SCL")
        ok = scl.neq(cloud_classes[0])
        for cls in cloud_classes[1:]:
            ok = ok.And(scl.neq(cls))
        return img.updateMask(ok)

    def monthly_ndvi(year: int):
        """Pour une annee donnee : construit une image combinant le NDVI de chaque
        mois, masquee aux seules parcelles classees "mais" par la couche CDL."""
        corn = ee.Image(cfg["cdl_collection_template"].format(year=year)).select("cropland").eq(cfg["corn_cdl_code"])
        bands = []
        for month in months:
            start = ee.Date.fromYMD(year, month, 1)
            # Composite median de toutes les images Sentinel-2 du mois (reduit le
            # bruit et comble les trous laisses par le masquage des nuages).
            comp = (
                ee.ImageCollection(cfg["s2_collection"])
                .filterDate(start, start.advance(1, "month"))
                .filterBounds(counties)
                .map(mask_clouds)
                .median()
            )
            # NDVI = (proche infrarouge - rouge) / (proche infrarouge + rouge),
            # ici calcule via normalizedDifference sur les bandes B8 (NIR) et B4 (rouge).
            bands.append(comp.normalizedDifference(["B8", "B4"]).rename(_month_col(month)))
        return ee.Image.cat(bands).updateMask(corn)

    all_records = []
    for year in get_years(params):
        # reduceRegions calcule la moyenne du NDVI dans chaque comte, directement
        # sur les serveurs Google (on ne telecharge jamais les images brutes).
        # Le parametre "scale" (resolution en metres) doit etre precise explicitement :
        # sans lui, Earth Engine peut choisir une echelle incoherente quand on melange
        # des bandes Sentinel-2 (10m) avec un masque CDL (30m) -- voir docs/DATA_CARD.md.
        fc = monthly_ndvi(year).reduceRegions(
            collection=counties,
            reducer=ee.Reducer.mean(),
            scale=cfg["scale"],
            tileScale=cfg["tile_scale"],
        )
        features = fc.getInfo()["features"]
        for feature in features:
            props = feature["properties"]
            row = {"fips": props.get("GEOID"), "year": year}
            for month in months:
                row[_month_col(month)] = props.get(_month_col(month))
            all_records.append(row)
        logger.info("Earth Engine : %d comtes recuperes pour l'annee %d.", len(features), year)

    return pd.DataFrame(all_records)


def run(config_path: str = "configs/params.yaml") -> pd.DataFrame:
    """Point d'entree de l'etape : collecte le NDVI (reel ou simule), le sauvegarde
    en CSV, et ecrit un rapport de statistiques."""
    params = load_params(config_path)
    logger = get_logger(STAGE, params)

    source = params["ndvi"]["source"]
    if source == "real":
        try:
            df_ndvi = collect_real_ndvi(params, logger)
            if df_ndvi.empty:
                raise RuntimeError("Collecte Earth Engine vide.")
            out_path = Path(params["paths"]["ndvi_real_csv"])
        except Exception as exc:
            # Meme logique de repli que pour le rendement : une collecte reelle en
            # echec ne doit jamais bloquer tout le pipeline.
            logger.error(
                "Collecte NDVI reelle impossible (%s) - bascule sur le mode simule pour ne pas bloquer le pipeline.",
                exc,
            )
            target_fips = resolve_target_fips(params, logger)
            df_ndvi = simulate_ndvi(params, logger, target_fips)
            out_path = Path(params["paths"]["ndvi_csv"])
            source = "simulated (fallback)"
    else:
        target_fips = resolve_target_fips(params, logger)
        df_ndvi = simulate_ndvi(params, logger, target_fips)
        out_path = Path(params["paths"]["ndvi_csv"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_ndvi.to_csv(out_path, index=False)
    logger.info("NDVI (%s) sauvegarde : %s (%d lignes).", source, out_path, len(df_ndvi))

    write_stage_report(
        params["paths"]["reports_dir"],
        STAGE,
        n_in=len(df_ndvi),
        n_out=len(df_ndvi),
        extra={"source": source},
    )
    return df_ndvi


if __name__ == "__main__":
    run()
