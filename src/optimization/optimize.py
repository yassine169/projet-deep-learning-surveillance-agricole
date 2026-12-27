"""Tache 5, Partie B : recherche automatique des meilleurs hyperparametres (optimisation).

Au lieu d'essayer des hyperparametres "a la main" (dimension des encodeurs, taux
d'apprentissage, taille de batch...), on utilise la librairie Optuna qui essaie
plusieurs combinaisons intelligemment (pas au hasard pur) et garde la meilleure,
mesuree sur l'ensemble de validation (jamais sur le test, pour ne pas tricher).

Chaque essai ("trial") est une configuration de modele differente, entrainee quelques
epoques, et son resultat est enregistre dans MLflow pour pouvoir comparer tous les essais
plus tard.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import mlflow
import optuna
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.config import load_params
from src.common.logging_utils import get_logger
from src.data.dataset import MultimodalDataset, build_county_vocab
from src.models.multimodal import load_model_config
from src.train import train_one_seed

STAGE = "optimize"


def build_search_space(trial: optuna.Trial, modalities: list[str]) -> dict:
    """Espace de recherche justifie (Tache 5, Partie B.1) :
    - lr encodeurs / fusion separes (le code applique deja des groupes de lr distincts,
      Tache 4) ;
    - dimension commune de representation (meme echelle pour tous les encodeurs actifs) ;
    - batch_size, weight_decay (regularisation generale) ;
    - modality_dropout (seulement si plus d'une modalite -- n'a pas de sens sinon) ;
    - county_unk_dropout (seulement si la modalite comte est utilisee -- Tache 4 §4.4).
    Pas de "nombre de tetes/profondeur" de fusion (nos modules concat/late/film_gmu n'ont
    pas cet hyperparametre -- pas d'attention multi-tete dans cette architecture) ni de
    "strategie de degel d'encodeurs" (aucun encodeur pre-entraine a degeler, Tache 4 §4.3)."""
    overrides: dict = {}
    repr_dim = trial.suggest_categorical("repr_dim", [8, 16, 32])
    if "county" in modalities:
        overrides.setdefault("encoders", {})["county"] = {"emb_dim": repr_dim}
    if "weather" in modalities:
        overrides.setdefault("encoders", {})["weather"] = {"hidden_dim": repr_dim}
    if "ndvi" in modalities:
        overrides.setdefault("encoders", {})["ndvi"] = {"hidden_dim": repr_dim}

    overrides["lr_encoders"] = trial.suggest_float("lr_encoders", 1e-4, 5e-2, log=True)
    overrides["lr_fusion"] = trial.suggest_float("lr_fusion", 1e-4, 5e-2, log=True)
    overrides["weight_decay"] = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
    overrides["batch_size"] = trial.suggest_categorical("batch_size", [16, 32, 64])

    if len(modalities) > 1:
        overrides["modality_dropout"] = trial.suggest_float("modality_dropout", 0.0, 0.5)
    else:
        overrides["modality_dropout"] = 0.0
    if "county" in modalities:
        overrides["county_unk_dropout"] = trial.suggest_float("county_unk_dropout", 0.0, 0.5)
    return overrides


def run_study_for_variant(variant: str, params: dict, logger) -> optuna.Study:
    """Lance une "etude" Optuna pour UN modele (ex. fusion_retenue) : essaie plusieurs
    configurations d'hyperparametres (budget fixe de n_trials essais), entraine a chaque
    fois un modele complet, et garde en memoire celle qui donne le meilleur RMSE de
    validation. Chaque essai est aussi un run MLflow "imbrique" (nested) a l'interieur du
    run global de l'etude, pour pouvoir tout retrouver dans l'interface MLflow."""
    base_cfg = load_model_config(f"configs/models/{variant}.yaml")
    modalities = base_cfg["modalities"]
    opt_params = params["optimize"]

    norm_stats_path = Path(params["paths"]["processed_dir"]) / "normalization_stats.json"
    train_df = pd.read_csv(params["paths"]["train_csv"], dtype={"fips": str})
    county_vocab = build_county_vocab(train_df)

    def objective(trial: optuna.Trial) -> float:
        cfg = copy.deepcopy(base_cfg)
        overrides = build_search_space(trial, modalities)
        for k, v in overrides.items():
            if k == "encoders":
                cfg["encoders"].update(v)
            else:
                cfg[k] = v
        cfg["epochs"] = opt_params["epochs"]
        cfg["patience"] = opt_params["patience"]

        train_ds = MultimodalDataset(
            params["paths"]["train_csv"], norm_stats_path, county_vocab, modalities,
            county_unk_dropout_p=cfg.get("county_unk_dropout", 0.0),
        )
        val_ds = MultimodalDataset(params["paths"]["val_csv"], norm_stats_path, county_vocab, modalities)
        test_ds = MultimodalDataset(params["paths"]["test_csv"], norm_stats_path, county_vocab, modalities)

        with mlflow.start_run(run_name=f"{variant}_trial{trial.number}", nested=True):
            mlflow.log_params({f"optuna_{k}": v for k, v in trial.params.items()})
            mlflow.set_tags({"model_type": variant, "optuna_trial": trial.number})
            result = train_one_seed(
                opt_params["seed"], cfg, params["train"], train_ds, val_ds, test_ds,
                len(county_vocab), logger, optuna_trial=trial,
            )
            mlflow.log_metrics({"val_rmse": result["val"]["rmse"], "test_rmse": result["test"]["rmse"]})
        return result["val"]["rmse"]

    # TPESampler : au lieu de tirer les hyperparametres au hasard, Optuna apprend au fil des
    # essais quelles zones de l'espace de recherche donnent de bons resultats et les
    # explore davantage (methode "Tree-structured Parzen Estimator").
    # MedianPruner : arrete tot un essai qui se passe clairement moins bien que la mediane
    # des essais precedents, pour ne pas perdre de temps a l'entrainer jusqu'au bout.
    sampler = optuna.samplers.TPESampler(seed=opt_params["seed"])
    pruner = optuna.pruners.MedianPruner()
    study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner, study_name=f"optimize_{variant}")

    with mlflow.start_run(run_name=f"optuna_study_{variant}"):
        mlflow.set_tags({"model_type": variant, "stage": "hyperparameter_optimization"})
        mlflow.log_params({"n_trials": opt_params["n_trials"], "epochs_budget": opt_params["epochs"], "patience_budget": opt_params["patience"]})
        study.optimize(objective, n_trials=opt_params["n_trials"])
        mlflow.log_metrics({"best_val_rmse": study.best_value})

    return study


def save_study_outputs(variant: str, study: optuna.Study, base_cfg: dict, reports_dir: Path) -> None:
    """Sauvegarde les resultats de l'etude Optuna sur disque : l'historique de tous les
    essais (CSV), un resume JSON (meilleurs hyperparametres + importance de chacun), et
    un nouveau fichier de config `<variant>_optimized.yaml` qui contient la configuration
    de base avec les meilleurs hyperparametres trouves injectes dedans (prete a reentrainer
    un modele final avec)."""
    trials_df = study.trials_dataframe()
    trials_df.to_csv(reports_dir / f"optuna_trials_{variant}.csv", index=False)

    try:
        # "Importance" = a quel point chaque hyperparametre influence le resultat final
        # (calcule statistiquement a partir de tous les essais) -- utile pour savoir sur
        # quel reglage se concentrer en priorite si on devait relancer une recherche.
        importances = optuna.importance.get_param_importances(study)
    except Exception as e:
        importances = {"error": str(e)}

    output = {
        "variant": variant,
        "n_trials": len(study.trials),
        "n_pruned": sum(1 for t in study.trials if t.state == optuna.trial.TrialState.PRUNED),
        "best_value_val_rmse": study.best_value,
        "best_params": study.best_params,
        "param_importances": importances,
    }
    (reports_dir / f"optuna_best_{variant}.json").write_text(
        json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    optimized_cfg = copy.deepcopy(base_cfg)
    optimized_cfg["name"] = f"{variant}_optimized"
    best = study.best_params
    if "repr_dim" in best:
        for m in ["county", "weather", "ndvi"]:
            if m in optimized_cfg["encoders"]:
                key = "emb_dim" if m == "county" else "hidden_dim"
                optimized_cfg["encoders"][m][key] = best["repr_dim"]
    for k in ["lr_encoders", "lr_fusion", "weight_decay", "batch_size", "modality_dropout", "county_unk_dropout"]:
        if k in best:
            optimized_cfg[k] = best[k]

    out_yaml = Path("configs/models") / f"{variant}_optimized.yaml"
    out_yaml.write_text(yaml.safe_dump(optimized_cfg, sort_keys=False), encoding="utf-8")


def run(config_path: str = "configs/params.yaml") -> None:
    """Point d'entree de l'etape DVC `optimize` : pour chaque variante de modele declaree
    dans `configs/params.yaml` (ex. fusion_retenue, unimodal_weather...), lance une
    recherche d'hyperparametres Optuna et sauvegarde les resultats."""
    params = load_params(config_path)
    logger = get_logger(STAGE, params)
    reports_dir = Path(params["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    mlflow.set_experiment(params["mlflow"]["experiment_name"])

    for variant in params["train"]["variants"]:
        logger.info("=== Optimisation Optuna : %s (%d essais) ===", variant, params["optimize"]["n_trials"])
        base_cfg = load_model_config(f"configs/models/{variant}.yaml")
        study = run_study_for_variant(variant, params, logger)
        save_study_outputs(variant, study, base_cfg, reports_dir)
        logger.info("[%s] meilleur val_rmse=%.3f, params=%s", variant, study.best_value, study.best_params)


if __name__ == "__main__":
    run()
