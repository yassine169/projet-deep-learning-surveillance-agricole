from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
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
    return float(np.sqrt(np.mean((preds - targets) ** 2)))


def compute_r2(preds: np.ndarray, targets: np.ndarray) -> float:
    ss_res = np.sum((targets - preds) ** 2)
    ss_tot = np.sum((targets - targets.mean()) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def git_commit_hash() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:
        return "unknown"


def dvc_lock_hash() -> str:
    import hashlib

    path = Path("dvc.lock")
    if not path.exists():
        return "unknown"
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


@torch.no_grad()
def evaluate_loader(model: MultimodalModel, loader: DataLoader) -> dict:
    model.eval()
    all_preds, all_targets = [], []
    for batch in loader:
        preds = model(batch["inputs"], batch["mask"])
        all_preds.append(preds.numpy())
        all_targets.append(batch["y"].numpy())
    preds = np.concatenate(all_preds)
    targets = np.concatenate(all_targets)
    return {"rmse": compute_rmse(preds, targets), "r2": compute_r2(preds, targets)}


def train_one_seed(
    seed: int,
    model_cfg: dict,
    train_params: dict,
    train_ds: MultimodalDataset,
    val_ds: MultimodalDataset,
    test_ds: MultimodalDataset,
    county_vocab_size: int,
    logger,
) -> dict:
    set_seed(seed)

    train_loader = DataLoader(
        train_ds, batch_size=train_params["batch_size"], shuffle=True, collate_fn=collate_fn
    )
    val_loader = DataLoader(val_ds, batch_size=len(val_ds), shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=len(test_ds), shuffle=False, collate_fn=collate_fn)

    model = MultimodalModel(model_cfg, county_vocab_size)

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
    loss_fn = torch.nn.MSELoss()

    best_val_rmse = float("inf")
    best_state = None
    epochs_without_improvement = 0
    history = []

    for epoch in range(train_params["epochs"]):
        model.train()
        epoch_losses = []
        t0 = time.time()
        for batch in train_loader:
            optimizer.zero_grad()
            preds = model(batch["inputs"], batch["mask"], apply_modality_dropout=True)
            loss = loss_fn(preds, batch["y"])
            loss.backward()
            optimizer.step()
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
            mlflow.log_metrics(
                {"train_loss": train_loss, "val_rmse": val_metrics["rmse"], "val_r2": val_metrics["r2"]},
                step=epoch,
            )

        if val_metrics["rmse"] < best_val_rmse - 1e-6:
            best_val_rmse = val_metrics["rmse"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= train_params["patience"]:
                logger.info("Early stopping a l'epoque %d (seed=%d)", epoch, seed)
                break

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
            mlflow.log_artifact(model_config_path)
            seed_results.append(result)
            logger.info(
                "[%s] seed=%d val_rmse=%.3f test_rmse=%.3f (%d epoques, %d params)",
                variant, seed, result["val"]["rmse"], result["test"]["rmse"],
                result["n_epochs_trained"], result["n_params"],
            )

    best = min(seed_results, key=lambda r: r["val"]["rmse"])

    model_dir = Path("models") / variant
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best["model"].state_dict(), model_dir / "model.pt")
    save_county_vocab(county_vocab, model_dir / "county_vocab.json")
    (model_dir / "model_config.yaml").write_text(
        Path(model_config_path).read_text(encoding="utf-8"), encoding="utf-8"
    )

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
        "Entrainement termine pour %s : test_rmse=%.3f +/- %.3f (3 graines)",
        variant, summary["test_rmse_mean"], summary["test_rmse_std"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-config", required=True, help="Chemin vers configs/models/<variant>.yaml")
    args = parser.parse_args()
    run(args.model_config)
