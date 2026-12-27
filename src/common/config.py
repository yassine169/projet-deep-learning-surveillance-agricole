"""Chargement de la configuration du projet.

Toutes les etapes du pipeline (ingestion, validation, nettoyage, split...) lisent leurs
parametres (chemins de fichiers, seuils, annees...) via ce module, jamais ecrits "en dur"
dans le code. Ca permet de changer une valeur en modifiant uniquement configs/params.yaml.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

# Fichier de configuration utilise par defaut si aucun chemin n'est precise.
DEFAULT_CONFIG_PATH = Path("configs/params.yaml")

# Charge les variables du fichier .env (cles d'API comme NASS_KEY) dans l'environnement,
# pour que os.environ.get(...) puisse les lire ailleurs dans le projet.
load_dotenv()


def load_params(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Lit configs/params.yaml et renvoie son contenu sous forme de dictionnaire Python."""
    config_path = Path(config_path)
    if not config_path.exists():
        # Erreur explicite plutot qu'un plantage obscur plus loin dans le pipeline.
        raise FileNotFoundError(
            f"Fichier de configuration introuvable : {config_path}. "
            "Lance les commandes depuis la racine du projet."
        )
    with config_path.open("r", encoding="utf-8") as f:
        params = yaml.safe_load(f)
    return params


def get_years(params: dict[str, Any]) -> list[int]:
    """Renvoie les annees a traiter : un petit echantillon en mode CI (params['sample']),
    sinon la liste complete (2019-2021) pour une execution normale."""
    years_cfg = params["years"]
    return years_cfg["sample"] if params.get("sample", False) else years_cfg["full"]


def resolve_path(params: dict[str, Any], key: str) -> Path:
    """Raccourci pour recuperer un chemin declare dans params['paths'][key]."""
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
