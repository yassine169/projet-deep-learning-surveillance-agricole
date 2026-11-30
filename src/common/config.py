from __future__ import annotations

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
