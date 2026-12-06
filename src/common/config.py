from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

DEFAULT_CONFIG_PATH = Path("configs/params.yaml")

load_dotenv()


def load_params(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(
            f"Fichier de configuration introuvable : {config_path}. "
            "Lance les commandes depuis la racine du projet."
        )
    with config_path.open("r", encoding="utf-8") as f:
        params = yaml.safe_load(f)
    return params


def get_years(params: dict[str, Any]) -> list[int]:
    years_cfg = params["years"]
    return years_cfg["sample"] if params.get("sample", False) else years_cfg["full"]


def resolve_path(params: dict[str, Any], key: str) -> Path:
    return Path(params["paths"][key])


def resolve_ndvi_path(params: dict[str, Any]) -> Path:
    """Chemin du CSV NDVI a utiliser, base sur ce que la derniere execution de
    ingest_ndvi a REELLEMENT produit (reports/ingest_ndvi_stats.json), pas sur la
    config seule. Evite d'utiliser un ancien fichier "real" reste sur le disque
    alors que la collecte reelle vient d'echouer et de retomber en simule (voir
    docs/DATA_CARD.md)."""
    stats_path = Path(params["paths"]["reports_dir"]) / "ingest_ndvi_stats.json"
    if stats_path.exists():
        source = json.loads(stats_path.read_text(encoding="utf-8")).get("source", "")
        real_path = Path(params["paths"]["ndvi_real_csv"])
        if source.startswith("real") and real_path.exists():
            return real_path
    return Path(params["paths"]["ndvi_csv"])
