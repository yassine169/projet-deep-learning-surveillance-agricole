"""Script d'entrainement (Tache 4, Partie D) : entraine une variante de modele
(unimodal, fusion simple ou fusion retenue) sur plusieurs graines, journalise
chaque run dans MLflow (parametres, metriques, artefacts), et ecrit un resume
multi-graines dans reports/train_<variant>_seeds.json.

Usage : python -m src.train --model-config configs/models/<variant>.yaml
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # pas d'affichage graphique interactif (on tourne en CI/serveur)
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import load_params
from src.common.logging_utils import get_logger
from src.common.seeding import set_seed
from src.data.dataset import MultimodalDataset, build_county_vocab, collate_fn, save_county_vocab
from src.models.multimodal import MultimodalModel, load_model_config

STAGE = "train"


def compute_rmse(preds: np.ndarray, targets: np.ndarray) -> float:
    """Racine de l'erreur quadratique moyenne (bu/acre) -- metrique principale du projet."""
    return float(np.sqrt(np.mean((preds - targets) ** 2)))


def compute_r2(preds: np.ndarray, targets: np.ndarray) -> float:
    """Coefficient de determination R^2 : proportion de la variance du rendement
    expliquee par le modele (1 = parfait, 0 = pas mieux que la moyenne)."""
    ss_res = np.sum((targets - preds) ** 2)
    ss_tot = np.sum((targets - targets.mean()) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def git_commit_hash() -> str:
    """Hash du commit Git courant, pour tracer dans MLflow exactement quelle version
    du code a produit ce run (traçabilite demandee en Tache 4, Partie D.3)."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:
        return "unknown"


def dvc_lock_hash() -> str:
    """Empreinte de dvc.lock (donc, indirectement, de la version des donnees utilisees),
    tracee dans MLflow en complement du hash Git."""
    import hashlib

    path = Path("dvc.lock")
    if not path.exists():
        return "unknown"
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


@torch.no_grad()
def evaluate_loader(model: MultimodalModel, loader: DataLoader) -> dict:
    """Passe le modele en mode evaluation (pas de dropout/gradient) et calcule
    RMSE + R^2 sur l'ensemble du DataLoader donne (val ou test)."""
    model.eval()
    all_preds, all_targets = [], []
    for batch in loader:
        preds = model(batch["inputs"], batch["mask"])
        all_preds.append(preds.numpy())
        all_targets.append(batch["y"].numpy())
    preds = np.concatenate(all_preds)
    targets = np.concatenate(all_targets)
    return {"rmse": compute_rmse(preds, targets), "r2": compute_r2(preds, targets)}


def effective_train_params(model_cfg: dict, train_params: dict) -> dict:
    """Permet a une config de modele (configs/models/*.yaml) de surcharger localement les
    hyperparametres globaux de configs/params.yaml:train -- necessaire pour que l'optimisation
    Optuna (Tache 5, Partie B) puisse tester des lr/batch_size/epochs differents par variante
    sans dupliquer toute la logique d'entrainement. Sans surcharge, comportement inchange."""
    overridable = ["lr_encoders", "lr_fusion", "weight_decay", "batch_size", "epochs", "patience"]
    merged = dict(train_params)
    for key in overridable:
        if key in model_cfg:
            merged[key] = model_cfg[key]
    return merged


def train_one_seed(
    seed: int,
    model_cfg: dict,
    train_params: dict,
    train_ds: MultimodalDataset,
    val_ds: MultimodalDataset,
    test_ds: MultimodalDataset,
    county_vocab_size: int,
    logger,
    optuna_trial=None,
) -> dict:
    """Entraine un modele complet pour UNE graine donnee : boucle d'epoques avec
    arret anticipe (early stopping) sur le RMSE de validation, puis evaluation
    finale sur test avec le meilleur point de controle rencontre."""
    set_seed(seed)  # graines Python/NumPy/PyTorch fixees pour la reproductibilite
    train_params = effective_train_params(model_cfg, train_params)

    train_loader = DataLoader(
        train_ds, batch_size=train_params["batch_size"], shuffle=True, collate_fn=collate_fn
    )
    # Val/test sont evalues d'un seul coup (un seul "batch" de la taille du dataset
    # entier) : pas besoin de les decouper, ils ne servent qu'a mesurer, pas a entrainer.
    val_loader = DataLoader(val_ds, batch_size=len(val_ds), shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=len(test_ds), shuffle=False, collate_fn=collate_fn)

    model = MultimodalModel(model_cfg, county_vocab_size)

    # Deux groupes de parametres avec des taux d'apprentissage differents : les
    # encodeurs (souvent plus lents a ajuster) et le reste (fusion + tete).
    encoder_params = list(model.encoders.parameters())
    fusion_head_params = list(model.fusion.parameters())
    if model.head is not None:
        fusion_head_params += list(model.head.parameters())
    optimizer = torch.optim.Adam(
        [
            {"params": encoder_params, "lr": train_params["lr_encoders"]},
            {"params": fusion_head_params, "lr": train_params["lr_fusion"]},
        ],
        weight_decay=train_params["weight_decay"],
    )
    loss_fn = torch.nn.MSELoss()  # erreur quadratique moyenne : la perte a minimiser

    best_val_rmse = float("inf")
    best_state = None
    epochs_without_improvement = 0
    history = []

    for epoch in range(train_params["epochs"]):
        model.train()
        epoch_losses = []
        t0 = time.time()
        for batch in train_loader:
            optimizer.zero_grad()  # on remet les gradients a zero avant chaque batch
            preds = model(batch["inputs"], batch["mask"], apply_modality_dropout=True)
            loss = loss_fn(preds, batch["y"])
            loss.backward()  # calcule les gradients (retropropagation)
            optimizer.step()  # met a jour les poids du modele
            epoch_losses.append(loss.item())
        epoch_time = time.time() - t0

        val_metrics = evaluate_loader(model, val_loader)
        train_loss = float(np.mean(epoch_losses))
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_rmse": val_metrics["rmse"],
                "val_r2": val_metrics["r2"],
                "epoch_time_s": epoch_time,
            }
        )
        if mlflow.active_run():
            # On journalise la courbe d'apprentissage epoque par epoque dans MLflow.
            mlflow.log_metrics(
                {"train_loss": train_loss, "val_rmse": val_metrics["rmse"], "val_r2": val_metrics["r2"]},
                step=epoch,
            )

        if val_metrics["rmse"] < best_val_rmse - 1e-6:
            # Nouveau meilleur RMSE de validation : on sauvegarde une copie des poids
            # (c'est CE point de controle qui sera utilise a la fin, pas le dernier).
            best_val_rmse = val_metrics["rmse"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= train_params["patience"]:
                # Arret anticipe (early stopping) : trop d'epoques sans amelioration,
                # pas la peine de continuer (et ca evite le sur-apprentissage).
                logger.info("Early stopping a l'epoque %d (seed=%d)", epoch, seed)
                break

        if optuna_trial is not None:
            # Integration avec l'optimisation d'hyperparametres (Tache 5, Partie B) :
            # Optuna peut decider d'arreter ("pruner") un essai manifestement mauvais
            # avant la fin de l'entrainement, pour economiser du temps de calcul.
            import optuna

            optuna_trial.report(val_metrics["rmse"], step=epoch)
            if optuna_trial.should_prune():
                raise optuna.TrialPruned()

    # On revient aux poids du MEILLEUR point de controle (pas forcement le dernier)
    # avant de calculer les metriques finales.
    model.load_state_dict(best_state)
    val_metrics = evaluate_loader(model, val_loader)
    test_metrics = evaluate_loader(model, test_loader)
    n_params = sum(p.numel() for p in model.parameters())

    return {
        "seed": seed,
        "val": val_metrics,
        "test": test_metrics,
        "n_params": n_params,
        "n_epochs_trained": len(history),
        "avg_epoch_time_s": float(np.mean([h["epoch_time_s"] for h in history])),
        "history": history,
        "model": model,
    }


def run(model_config_path: str, config_path: str = "configs/params.yaml") -> None:
    """Point d'entree de l'etape DVC `train` : entraine la variante de modele donnee
    sur toutes les graines configurees, journalise chaque run dans MLflow, sauvegarde
    le meilleur modele sur disque, et ecrit un resume multi-graines dans reports/."""
    params = load_params(config_path)
    logger = get_logger(STAGE, params)
    model_cfg = load_model_config(model_config_path)
    variant = model_cfg["name"]
    train_params = params["train"]

    train_df = pd.read_csv(params["paths"]["train_csv"], dtype={"fips": str})
    county_vocab = build_county_vocab(train_df)
    norm_stats_path = Path(params["paths"]["processed_dir"]) / "normalization_stats.json"

    train_ds = MultimodalDataset(
        params["paths"]["train_csv"], norm_stats_path, county_vocab, model_cfg["modalities"],
        county_unk_dropout_p=model_cfg.get("county_unk_dropout", 0.0),
    )
    val_ds = MultimodalDataset(
        params["paths"]["val_csv"], norm_stats_path, county_vocab, model_cfg["modalities"]
    )
    test_ds = MultimodalDataset(
        params["paths"]["test_csv"], norm_stats_path, county_vocab, model_cfg["modalities"]
    )

    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    mlflow.set_experiment(params["mlflow"]["experiment_name"])

    git_hash = git_commit_hash()
    dvc_hash = dvc_lock_hash()

    seed_results = []
    for seed in train_params["seeds"]:
        # Un run MLflow distinct par graine : on peut ainsi comparer les graines
        # entre elles dans l'interface MLflow, et calculer moyenne/ecart-type apres.
        with mlflow.start_run(run_name=f"{variant}_seed{seed}"):
            mlflow.log_params(
                {
                    "model_name": variant,
                    "modalities": ",".join(model_cfg["modalities"]),
                    "fusion": model_cfg["fusion"]["name"],
                    "modality_dropout": model_cfg.get("modality_dropout", 0.0),
                    "seed": seed,
                    "epochs_max": train_params["epochs"],
                    "patience": train_params["patience"],
                    "batch_size": train_params["batch_size"],
                    "lr_encoders": train_params["lr_encoders"],
                    "lr_fusion": train_params["lr_fusion"],
                }
            )
            mlflow.set_tags({"model_type": variant, "git_commit": git_hash, "dvc_lock_hash": dvc_hash})

            result = train_one_seed(
                seed, model_cfg, train_params, train_ds, val_ds, test_ds, len(county_vocab), logger
            )
            mlflow.log_metrics(
                {
                    "final_val_rmse": result["val"]["rmse"],
                    "final_val_r2": result["val"]["r2"],
                    "final_test_rmse": result["test"]["rmse"],
                    "final_test_r2": result["test"]["r2"],
                }
            )
            mlflow.log_artifact(model_config_path)  # garde une copie exacte de la config utilisee
            seed_results.append(result)
            logger.info(
                "[%s] seed=%d val_rmse=%.3f test_rmse=%.3f (%d epoques, %d params)",
                variant, seed, result["val"]["rmse"], result["test"]["rmse"],
                result["n_epochs_trained"], result["n_params"],
            )

    # Parmi toutes les graines, on garde pour la suite (sauvegarde disque, courbe
    # d'apprentissage) celle qui a obtenu le meilleur RMSE de validation.
    best = min(seed_results, key=lambda r: r["val"]["rmse"])

    model_dir = Path("models") / variant
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best["model"].state_dict(), model_dir / "model.pt")
    save_county_vocab(county_vocab, model_dir / "county_vocab.json")
    (model_dir / "model_config.yaml").write_text(
        Path(model_config_path).read_text(encoding="utf-8"), encoding="utf-8"
    )

    # Courbe d'apprentissage (perte train + RMSE validation par epoque) de la
    # meilleure graine, sauvegardee comme figure pour le rapport.
    plots_dir = Path(params["paths"]["reports_dir"]) / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    history = best["history"]
    plt.figure(figsize=(6, 3.5))
    plt.plot([h["epoch"] for h in history], [h["train_loss"] for h in history], label="train_loss (MSE)")
    plt.plot([h["epoch"] for h in history], [h["val_rmse"] for h in history], label="val_rmse")
    plt.xlabel("Epoque")
    plt.title(f"{variant} : courbe d'apprentissage (meilleure graine={best['seed']})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / f"{variant}_learning_curve.png", dpi=110)
    plt.close()

    # Resume multi-graines (moyenne +/- ecart-type) : c'est ce fichier qui permet de
    # mesurer si un ecart entre deux modeles est "reel" ou juste du bruit entre graines.
    summary = {
        "variant": variant,
        "n_params": best["n_params"],
        "avg_epoch_time_s": round(float(np.mean([r["avg_epoch_time_s"] for r in seed_results])), 4),
        "seeds": [
            {
                "seed": r["seed"],
                "val_rmse": r["val"]["rmse"],
                "val_r2": r["val"]["r2"],
                "test_rmse": r["test"]["rmse"],
                "test_r2": r["test"]["r2"],
                "n_epochs_trained": r["n_epochs_trained"],
            }
            for r in seed_results
        ],
        "test_rmse_mean": float(np.mean([r["test"]["rmse"] for r in seed_results])),
        "test_rmse_std": float(np.std([r["test"]["rmse"] for r in seed_results])),
        "test_r2_mean": float(np.mean([r["test"]["r2"] for r in seed_results])),
        "test_r2_std": float(np.std([r["test"]["r2"] for r in seed_results])),
        "best_seed": best["seed"],
        "best_seed_history": best["history"],
        "git_commit": git_hash,
        "dvc_lock_hash": dvc_hash,
    }
    reports_dir = Path(params["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / f"train_{variant}_seeds.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    logger.info(
        "Entrainement termine pour %s : test_rmse=%.3f +/- %.3f (%d graines)",
        variant, summary["test_rmse_mean"], summary["test_rmse_std"], len(seed_results),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-config", required=True, help="Chemin vers configs/models/<variant>.yaml")
    args = parser.parse_args()
    run(args.model_config)
