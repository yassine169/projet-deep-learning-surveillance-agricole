"""Demonstration minimale de suivi d'experiences MLflow, pour preparer la
Tache 4 (entrainement/evaluation des modeles de fusion).

Ce script n'entraine AUCUN modele reel : il logge des parametres et metriques
d'EXEMPLE (une baseline fictive), uniquement pour montrer que l'infrastructure
de suivi est en place et prete a etre branchee sur le vrai entrainement
(src/fusion/, stage "train" commente dans dvc.yaml).

Usage :
    .venv/Scripts/python scripts/mlflow_demo.py
    .venv/Scripts/python -m mlflow ui --backend-store-uri mlruns   # pour visualiser
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import mlflow

warnings.filterwarnings("ignore")  # mlflow emet des warnings pydantic non bloquants
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import load_params  # noqa: E402


def main() -> None:
    params = load_params()
    mlflow_cfg = params["mlflow"]

    mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])
    mlflow.set_experiment(mlflow_cfg["experiment_name"])

    with mlflow.start_run(run_name="baseline_exemple_tache3"):
        # Parametres d'exemple (ceux d'une future baseline ridge/random forest,
        # voir docs/partie_B_fusion.md §B.3 "Baselines de comparaison")
        mlflow.log_params(
            {
                "modele": "baseline_exemple",
                "split_strategy": params["split"]["strategy"],
                "train_years": str(params["split"]["train_years"]),
                "seed": params["seed"],
                "n_countries": len(params["countries"]),
            }
        )

        # Metriques d'exemple (valeurs fictives - AUCUN entrainement reel n'a
        # lieu ici, voir docstring du script)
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
