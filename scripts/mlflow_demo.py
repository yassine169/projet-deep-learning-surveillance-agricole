"""Demo Tache 3 (Partie A, point 8 "anticiper la suite") : montre comment enregistrer
un run MLflow factice, juste pour prouver que le suivi d'experiences est deja branche
avant meme le vrai entrainement (qui arrive en Tache 4).

ATTENTION (trouve lors d'une relecture ulterieure) : ce script est reste ecrit pour
l'ancien jeu de donnees (Kaggle, plusieurs pays) et utilise des cles de config
(params["split"]["train_years"], params["countries"]) qui n'existent plus dans
configs/params.yaml depuis le passage aux vraies donnees Iowa -- il planterait si on
le relancait tel quel. Le vrai suivi MLflow fonctionne depuis la Tache 4 via
src/train.py, qui est le script a utiliser en pratique (voir aussi `make mlflow-ui`).
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import mlflow

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # pour pouvoir importer "src.*" depuis scripts/

from src.common.config import load_params

warnings.filterwarnings("ignore")


def main() -> None:
    """Demarre un run MLflow "bidon" (metriques a 0, juste pour la demo) et l'enregistre."""
    params = load_params()
    mlflow_cfg = params["mlflow"]

    mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])  # ou MLflow ecrit ses donnees (ex. sqlite local)
    mlflow.set_experiment(mlflow_cfg["experiment_name"])  # regroupe les runs sous un meme nom

    with mlflow.start_run(run_name="baseline_exemple_tache3"):
        # log_params : enregistre la configuration utilisee pour ce run (pour pouvoir la retrouver plus tard)
        mlflow.log_params(
            {
                "modele": "baseline_exemple",
                "split_strategy": params["split"]["strategy"],
                "train_years": str(params["split"]["train_years"]),
                "seed": params["seed"],
                "n_countries": len(params["countries"]),
            }
        )

        # log_metrics : enregistre les resultats mesures (ici 0.0, puisqu'aucun vrai entrainement n'a lieu)
        mlflow.log_metrics(
            {
                "rmse_exemple": 0.0,
                "r2_exemple": 0.0,
            }
        )

        mlflow.set_tag("statut", "demonstration - aucun entrainement reel, voir Tache 4")

    print(f"Run MLflow enregistre dans : {mlflow_cfg['tracking_uri']}")
    print(f"Experience : {mlflow_cfg['experiment_name']}")
    print(f"Pour visualiser : .venv/Scripts/python -m mlflow ui --backend-store-uri {mlflow_cfg['tracking_uri']}")


if __name__ == "__main__":
    main()
