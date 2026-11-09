from __future__ import annotations

import hashlib
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.config import get_years, load_params
from src.common.logging_utils import get_logger
from src.common.stats_report import write_stage_report

STAGE = "ingest_ndvi"


def _stable_seed(base_seed: int, country: str, year: int) -> int:
    key = f"{base_seed}:{country}:{year}".encode()
    return int(hashlib.sha256(key).hexdigest()[:8], 16)


def simulate_ndvi(params: dict, logger) -> pd.DataFrame:
    logger.warning(
        "NDVI SIMULE (bruit aleatoire, pas une vraie mesure satellite) - "
        "voir configs/params.yaml: ndvi.source pour activer la collecte reelle."
    )
    cfg = params["ndvi"]["simulated"]
    base_seed = params["seed"]

    records = []
    for country in params["countries"]:
        for year in get_years(params):
            rng = np.random.default_rng(_stable_seed(base_seed, country, year))
            value = np.clip(rng.normal(loc=cfg["mean"], scale=cfg["std"]), cfg["clip_min"], cfg["clip_max"])
            records.append({"country": country, "year": year, "ndvi_mean": round(float(value), 3)})
    return pd.DataFrame(records)


def _bbox_around(lat: float, lon: float, half_side_deg: float) -> list[float]:
    return [lon - half_side_deg, lat - half_side_deg, lon + half_side_deg, lat + half_side_deg]


def fetch_real_ndvi_for_country_year(
    country: str, lat: float, lon: float, year: int, params: dict, logger
) -> float | None:
    import planetary_computer
    import rasterio
    from pystac_client import Client
    from rasterio.warp import transform_bounds
    from rasterio.windows import from_bounds

    ndvi_cfg = params["ndvi"]["real"]
    catalog = Client.open(ndvi_cfg["stac_url"], modifier=planetary_computer.sign_inplace)

    bbox = _bbox_around(lat, lon, ndvi_cfg["half_bbox_deg"])
    search = catalog.search(
        collections=[ndvi_cfg["collection"]],
        bbox=bbox,
        datetime=f"{year}-01-01/{year}-12-31",
        query={"eo:cloud_cover": {"lt": ndvi_cfg["max_cloud_cover_pct"]}},
        max_items=1,
        sortby=[{"field": "eo:cloud_cover", "direction": "asc"}],
    )
    items = list(search.item_collection())
    if not items:
        logger.warning(
            "Aucune scene Sentinel-2 trouvee pour %s/%s (bbox=%s, cloud<%s%%).",
            country, year, bbox, ndvi_cfg["max_cloud_cover_pct"],
        )
        return None

    item = items[0]
    logger.info(
        "Scene retenue pour %s/%s : %s (nuages=%.1f%%)",
        country, year, item.id, item.properties.get("eo:cloud_cover", float("nan")),
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with rasterio.open(item.assets["B04"].href) as red_ds:
            bbox_proj = transform_bounds("EPSG:4326", red_ds.crs, *bbox)
            window = from_bounds(*bbox_proj, transform=red_ds.transform)
            red = red_ds.read(1, window=window).astype("float32")
        with rasterio.open(item.assets["B08"].href) as nir_ds:
            bbox_proj = transform_bounds("EPSG:4326", nir_ds.crs, *bbox)
            window = from_bounds(*bbox_proj, transform=nir_ds.transform)
            nir = nir_ds.read(1, window=window, out_shape=red.shape).astype("float32")
        with rasterio.open(item.assets["SCL"].href) as scl_ds:
            bbox_proj = transform_bounds("EPSG:4326", scl_ds.crs, *bbox)
            window = from_bounds(*bbox_proj, transform=scl_ds.transform)
            scl = scl_ds.read(
                1, window=window, out_shape=red.shape, resampling=rasterio.enums.Resampling.nearest
            )

    cloud_mask = np.isin(scl, ndvi_cfg["scl_cloud_classes"])
    denom = nir + red
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = np.where(denom != 0, (nir - red) / denom, np.nan)
    ndvi = np.where(cloud_mask, np.nan, ndvi)

    valid_ratio = np.isfinite(ndvi).mean()
    if valid_ratio < 0.05:
        logger.warning(
            "%s/%s : trop de pixels nuageux/invalides (%.1f%% valides), NDVI ecarte.",
            country, year, valid_ratio * 100,
        )
        return None

    return float(np.nanmean(ndvi))


def collect_real_ndvi(params: dict, logger) -> pd.DataFrame:
    records = []
    for country, (lat, lon) in params["countries"].items():
        for year in get_years(params):
            try:
                value = fetch_real_ndvi_for_country_year(country, lat, lon, year, params, logger)
            except Exception as exc:
                logger.error("Echec collecte NDVI reelle pour %s/%s : %s", country, year, exc)
                value = None
            if value is not None:
                records.append({"country": country, "year": year, "ndvi_mean": round(value, 3)})
    return pd.DataFrame(records)


def run(config_path: str = "configs/params.yaml") -> pd.DataFrame:
    params = load_params(config_path)
    logger = get_logger(STAGE, params)

    source = params["ndvi"]["source"]
    if source == "real":
        df_ndvi = collect_real_ndvi(params, logger)
        out_path = Path(params["paths"]["ndvi_real_csv"])
        if df_ndvi.empty:
            logger.error("Collecte NDVI reelle vide, bascule sur le mode simule pour ne pas bloquer le pipeline.")
            df_ndvi = simulate_ndvi(params, logger)
            out_path = Path(params["paths"]["ndvi_csv"])
            source = "simulated (fallback)"
    else:
        df_ndvi = simulate_ndvi(params, logger)
        out_path = Path(params["paths"]["ndvi_csv"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_ndvi.to_csv(out_path, index=False)
    logger.info("NDVI (%s) sauvegarde : %s (%d lignes)", source, out_path, len(df_ndvi))

    n_expected = len(params["countries"]) * len(get_years(params))
    write_stage_report(
        params["paths"]["reports_dir"],
        STAGE,
        n_in=n_expected,
        n_out=len(df_ndvi),
        extra={"source": source},
    )
    return df_ndvi


if __name__ == "__main__":
    run()
