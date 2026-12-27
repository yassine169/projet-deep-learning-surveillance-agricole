"""Charge le modele a servir depuis le registre MLflow (jamais un fichier copie a la main).

Le registre MLflow garde un historique de toutes les versions entrainees d'un modele ; on lui
demande ici "donne-moi la version qui porte l'etiquette (alias) production", pour etre sur
d'utiliser exactement le modele qui a ete valide, meme si d'autres versions existent a cote.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import mlflow
import mlflow.pytorch
import yaml
from mlflow.tracking import MlflowClient

from src.common.config import load_params
from src.data.dataset import UNKNOWN_COUNTY_TOKEN
from src.models.multimodal import MultimodalModel

# Dossier local ou on recopie temporairement les fichiers annexes du modele (config, vocabulaire
# des comtes, stats de normalisation) telecharges depuis MLflow -- evite de les re-telecharger a
# chaque demarrage si le meme "run" a deja ete utilise.
ARTIFACT_CACHE_DIR = Path(".mlflow_artifact_cache")


@dataclass
class ServedModel:
    """Tout ce dont l'inference a besoin, charge depuis le registre MLflow (alias
    "production") -- jamais un fichier copie a la main (Tache 6, Partie A.2)."""

    model: MultimodalModel
    model_cfg: dict
    county_vocab: dict[str, int]
    normalization_stats: dict
    model_name: str
    model_version: str
    run_id: str
    git_commit: str
    creation_timestamp_ms: int


def _tracking_uri(params: dict) -> str:
    """Adresse du serveur MLflow a utiliser (variable d'environnement en priorite, sinon la
    valeur par defaut de la config) -- utile pour pointer vers un MLflow different en Docker."""
    return os.environ.get("MLFLOW_TRACKING_URI", params["mlflow"]["tracking_uri"])


def load_production_model(config_path: str = "configs/params.yaml", model_name: str | None = None) -> ServedModel:
    """Va chercher dans MLflow la version du modele marquee "production" et la charge en
    memoire, prete a faire des predictions. Etapes : 1) demander au registre quelle version a
    l'alias "production", 2) telecharger ses fichiers annexes (config, vocabulaire des comtes,
    stats de normalisation), 3) charger les vrais poids du reseau de neurones PyTorch."""
    params = load_params(config_path)
    mlflow.set_tracking_uri(_tracking_uri(params))
    client = MlflowClient()

    # Nom du modele enregistre dans MLflow (par defaut : la fusion retenue optimisee).
    name = model_name or os.environ.get("MODEL_NAME", "fusion_retenue_optimized")
    version_info = client.get_model_version_by_alias(name, "production")
    run_id = version_info.run_id
    run = client.get_run(run_id)

    # Les fichiers annexes (pas les poids du modele) sont stockes comme "artefacts" du run
    # d'entrainement correspondant -- on les telecharge dans un dossier local temporaire.
    cache_dir = ARTIFACT_CACHE_DIR / run_id
    cache_dir.mkdir(parents=True, exist_ok=True)
    config_path_local = client.download_artifacts(run_id, "model_config.yaml", str(cache_dir))
    vocab_path_local = client.download_artifacts(run_id, "county_vocab.json", str(cache_dir))
    norm_stats_path_local = client.download_artifacts(run_id, "normalization_stats.json", str(cache_dir))

    model_cfg = yaml.safe_load(Path(config_path_local).read_text(encoding="utf-8"))
    county_vocab = json.loads(Path(vocab_path_local).read_text(encoding="utf-8"))
    normalization_stats = json.loads(Path(norm_stats_path_local).read_text(encoding="utf-8"))

    # Charge les vrais poids du reseau de neurones (le modele PyTorch entraine).
    pytorch_model = mlflow.pytorch.load_model(f"models:/{name}@production")
    pytorch_model.eval()  # mode "evaluation" : desactive le dropout, etc. (pas d'entrainement ici)

    return ServedModel(
        model=pytorch_model,
        model_cfg=model_cfg,
        county_vocab=county_vocab,
        normalization_stats=normalization_stats,
        model_name=name,
        model_version=str(version_info.version),
        run_id=run_id,
        git_commit=run.data.tags.get("git_commit", "unknown"),
        creation_timestamp_ms=version_info.creation_timestamp,
    )


def county_index(served: ServedModel, fips: str | None) -> int:
    """Convertit un code de comte (fips) en l'indice numerique que le modele attend. Si le
    comte est absent de la requete, ou s'il est inconnu du modele (jamais vu a l'entrainement),
    on utilise l'indice special "comte inconnu"."""
    if fips is None:
        return served.county_vocab[UNKNOWN_COUNTY_TOKEN]
    return served.county_vocab.get(fips, served.county_vocab[UNKNOWN_COUNTY_TOKEN])
