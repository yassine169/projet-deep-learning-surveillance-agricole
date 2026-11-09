from __future__ import annotations

import sys
import warnings
from pathlib import Path

import mlflow

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import load_params

warnings.filterwarnings("ignore")


def main() -> None:
    params = load_params()
    mlflow_cfg = params["mlflow"]

    mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])
    mlflow.set_experiment(mlflow_cfg["experiment_name"])

    with mlflow.start_run(run_name="baseline_exemple_tache3"):
        mlflow.log_params(
            {
                "modele": "baseline_exemple",
                "split_strategy": params["split"]["strategy"],
                "train_years": str(params["split"]["train_years"]),
                "seed": params["seed"],
                "n_countries": len(params["countries"]),
            }
        )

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
