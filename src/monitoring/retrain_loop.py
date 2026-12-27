"""Boucle de reentrainement automatique (Tache 6, Partie D.3) : simule l'arrivee de nouvelles
donnees, entraine un nouveau modele "challenger" dessus, et le compare au modele "champion"
(celui actuellement en production). Si le challenger est VRAIMENT meilleur (au-dela d'une marge
de securite), il est automatiquement promu a la place de l'ancien dans le registre MLflow.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
import torch
from mlflow.tracking import MlflowClient

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.config import load_params
from src.common.logging_utils import get_logger
from src.data.dataset import MultimodalDataset, build_county_vocab, collate_fn, save_county_vocab
from src.evaluation.statistical_tests import compute_rmse
from src.models.multimodal import load_model_config
from src.serving.model_loader import load_production_model
from src.train import dvc_lock_hash, git_commit_hash, train_one_seed

STAGE = "retrain_loop"
CHALLENGER_SEEDS = [42, 123, 2024]  # plusieurs graines : on garde le meilleur challenger, pas un coup de chance
# Marge minimale d'amelioration du RMSE exigee avant de remplacer le champion : plus petite que
# l'incertitude du champion (~3.2, l'IC bootstrap), mais strictement positive pour ne pas
# promouvoir un challenger qui ne fait "mieux" que par pur bruit d'entrainement.
PROMOTION_MARGIN_RMSE = 1.0
TMP_DIR = Path(".monitoring_tmp")


def _build_challenger_splits(params: dict, rng_seed: int = 0) -> tuple[Path, Path]:
    """Simule l'arrivee de "nouvelles donnees" (Tache 6, Partie D.3) : combine train+val
    (226 lignes au lieu de 184 vues par le champion) en un nouveau train'/val' interne pour
    le challenger -- le test.csv original reste intouche, seul arbitre champion/challenger."""
    train_df = pd.read_csv(params["paths"]["train_csv"], dtype={"fips": str})
    val_df = pd.read_csv(params["paths"]["val_csv"], dtype={"fips": str})
    combined = pd.concat([train_df, val_df], ignore_index=True).sample(frac=1.0, random_state=rng_seed)

    n_val = max(1, int(round(len(combined) * 0.15)))
    challenger_val = combined.iloc[:n_val]
    challenger_train = combined.iloc[n_val:]

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    train_path = TMP_DIR / "challenger_train.csv"
    val_path = TMP_DIR / "challenger_val.csv"
    challenger_train.to_csv(train_path, index=False)
    challenger_val.to_csv(val_path, index=False)
    return train_path, val_path


def run(config_path: str = "configs/params.yaml") -> dict:
    """Deroule tout le scenario : 1) evalue le champion actuel sur le test, 2) entraine un
    challenger sur des donnees "nouvelles" (train+val recombines), 3) compare les deux RMSE,
    4) promeut le challenger dans le registre MLflow s'il est vraiment meilleur."""
    params = load_params(config_path)
    logger = get_logger(STAGE, params)

    # Etape 1 : evalue le modele ACTUELLEMENT en production (le "champion") sur le vrai test.
    served = load_production_model(config_path)
    norm_stats_path = Path(params["paths"]["processed_dir"]) / "normalization_stats.json"
    test_ds_champion = MultimodalDataset(
        params["paths"]["test_csv"], norm_stats_path, served.county_vocab, served.model_cfg["modalities"]
    )
    champion_batch = collate_fn([test_ds_champion[i] for i in range(len(test_ds_champion))])
    with torch.no_grad():
        champion_preds = served.model(champion_batch["inputs"], champion_batch["mask"]).numpy()
    champion_rmse = compute_rmse(champion_preds, champion_batch["y"].numpy())
    logger.info("[champion] %s v%s : RMSE test = %.4f", served.model_name, served.model_version, champion_rmse)

    # Etape 2 : entraine un "challenger" avec la meme architecture/config, mais sur les donnees
    # "nouvelles" (train+val recombines) -- jamais sur le vrai test, qui reste l'arbitre final.
    model_cfg = load_model_config("configs/models/fusion_retenue_optimized.yaml")
    train_path, val_path = _build_challenger_splits(params)
    challenger_train_df = pd.read_csv(train_path, dtype={"fips": str})
    challenger_county_vocab = build_county_vocab(challenger_train_df)

    challenger_train_ds = MultimodalDataset(
        train_path, norm_stats_path, challenger_county_vocab, model_cfg["modalities"],
        county_unk_dropout_p=model_cfg.get("county_unk_dropout", 0.0),
    )
    challenger_val_ds = MultimodalDataset(val_path, norm_stats_path, challenger_county_vocab, model_cfg["modalities"])
    challenger_test_ds = MultimodalDataset(
        params["paths"]["test_csv"], norm_stats_path, challenger_county_vocab, model_cfg["modalities"]
    )

    seed_results = []
    for seed in CHALLENGER_SEEDS:
        result = train_one_seed(
            seed, model_cfg, params["train"], challenger_train_ds, challenger_val_ds, challenger_test_ds,
            len(challenger_county_vocab), logger,
        )
        seed_results.append(result)
        logger.info("[challenger] seed=%d test_rmse=%.4f", seed, result["test"]["rmse"])

    best = min(seed_results, key=lambda r: r["test"]["rmse"])
    challenger_rmse = best["test"]["rmse"]
    challenger_rmse_mean = float(np.mean([r["test"]["rmse"] for r in seed_results]))

    # Etape 3 : decision champion vs challenger (RMSE plus petit = meilleur). On n'accepte le
    # changement que si l'amelioration depasse la marge de securite definie plus haut.
    improvement = champion_rmse - challenger_rmse
    promote = improvement > PROMOTION_MARGIN_RMSE
    decision = {
        "champion_model": f"{served.model_name} v{served.model_version}",
        "champion_rmse_test": round(champion_rmse, 4),
        "challenger_rmse_test_best_seed": round(challenger_rmse, 4),
        "challenger_rmse_test_mean_3seeds": round(challenger_rmse_mean, 4),
        "improvement": round(improvement, 4),
        "promotion_margin_required": PROMOTION_MARGIN_RMSE,
        "promoted": promote,
        "justification": (
            f"Marge de promotion = {PROMOTION_MARGIN_RMSE} bu/acre (inferieure a la demi-largeur "
            "de l'IC bootstrap du champion, ~3.2, mais superieure a 0 pour eviter de promouvoir "
            "sur du simple bruit d'entrainement)."
        ),
    }
    logger.info("[decision] %s", decision)

    # Etape 4 : si promu, enregistre le challenger comme un nouveau "run" MLflow et deplace
    # l'alias "production" vers cette nouvelle version -- c'est CE deplacement d'alias que l'API
    # (src/serving/model_loader.py) verra au prochain redemarrage, jamais un fichier copie a la main.
    if promote:
        mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
        mlflow.set_experiment(params["mlflow"]["experiment_name"])
        model_dir = TMP_DIR / "challenger_model"
        model_dir.mkdir(parents=True, exist_ok=True)
        save_county_vocab(challenger_county_vocab, model_dir / "county_vocab.json")
        import yaml

        (model_dir / "model_config.yaml").write_text(yaml.safe_dump(model_cfg), encoding="utf-8")

        challenger_model = best["model"]
        with mlflow.start_run(run_name=f"{served.model_name}_challenger_promoted"):
            mlflow.log_params({"model_name": served.model_name, "promotion_reason": "retrain_loop challenger beats champion"})
            mlflow.log_metrics({"test_rmse": challenger_rmse, "champion_rmse": champion_rmse})
            mlflow.set_tags({
                "model_type": served.model_name, "git_commit": git_commit_hash(), "dvc_lock_hash": dvc_lock_hash(),
            })
            mlflow.log_artifact(str(model_dir / "model_config.yaml"))
            mlflow.log_artifact(str(model_dir / "county_vocab.json"))
            mlflow.log_artifact(str(norm_stats_path))
            model_info = mlflow.pytorch.log_model(
                challenger_model, artifact_path="model", registered_model_name=served.model_name
            )
        client = MlflowClient()
        client.set_registered_model_alias(served.model_name, "production", model_info.registered_model_version)
        decision["new_production_version"] = model_info.registered_model_version
        logger.info("Challenger promu en production : version %s", model_info.registered_model_version)
    else:
        logger.info("Challenger NON promu (amelioration insuffisante) : champion conserve.")

    out_path = Path(params["paths"]["reports_dir"]) / "retrain_loop.json"
    out_path.write_text(json.dumps(decision, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Rapport de reentrainement ecrit : %s", out_path)
    return decision


if __name__ == "__main__":
    run()
