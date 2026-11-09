"""Chargement centralise de configs/params.yaml.

Toutes les etapes du pipeline passent par load_params() : aucun chemin ni
seuil ne doit etre code en dur ailleurs dans src/.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path("configs/params.yaml")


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
    """Renvoie la liste d'annees a traiter selon le mode sample/full."""
    years_cfg = params["years"]
    return years_cfg["sample"] if params.get("sample", False) else years_cfg["full"]


def resolve_path(params: dict[str, Any], key: str) -> Path:
    """Resout un chemin defini dans paths.<key> relativement a la racine du projet."""
    return Path(params["paths"][key])
