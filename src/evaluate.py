from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import load_params
from src.common.logging_utils import get_logger
from src.data.dataset import MultimodalDataset, collate_fn, load_county_vocab
from src.models.multimodal import MultimodalModel, load_model_config
from src.train import compute_r2, compute_rmse

STAGE = "evaluate"


@torch.no_grad()
def predict(model: MultimodalModel, loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_preds, all_targets = [], []
    for batch in loader:
        preds = model(batch["inputs"], batch["mask"])
        all_preds.append(preds.numpy())
        all_targets.append(batch["y"].numpy())
    return np.concatenate(all_preds), np.concatenate(all_targets)


@torch.no_grad()
def predict_with_masked_modality(model: MultimodalModel, loader: DataLoader, masked_modality: str):
    model.eval()
    all_preds, all_targets = [], []
    for batch in loader:
        mask = dict(batch["mask"])
        mask[masked_modality] = torch.zeros_like(mask[masked_modality])
        preds = model(batch["inputs"], mask)
        all_preds.append(preds.numpy())
        all_targets.append(batch["y"].numpy())
    return np.concatenate(all_preds), np.concatenate(all_targets)


def run(variant: str, config_path: str = "configs/params.yaml") -> None:
    params = load_params(config_path)
    logger = get_logger(STAGE, params)

    model_dir = Path("models") / variant
    model_cfg = load_model_config(model_dir / "model_config.yaml")
    county_vocab = load_county_vocab(model_dir / "county_vocab.json")
    norm_stats_path = Path(params["paths"]["processed_dir"]) / "normalization_stats.json"

    test_ds = MultimodalDataset(
        params["paths"]["test_csv"], norm_stats_path, county_vocab, model_cfg["modalities"]
    )
    test_loader = DataLoader(test_ds, batch_size=len(test_ds), shuffle=False, collate_fn=collate_fn)

    model = MultimodalModel(model_cfg, len(county_vocab))
    model.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu"))

    preds, targets = predict(model, test_loader)
    test_rmse = compute_rmse(preds, targets)
    test_r2 = compute_r2(preds, targets)
    logger.info("[%s] Test final : RMSE=%.3f R2=%.3f (n=%d)", variant, test_rmse, test_r2, len(targets))

    ablation = {}
    if len(model_cfg["modalities"]) > 1:
        for modality in model_cfg["modalities"]:
            m_preds, m_targets = predict_with_masked_modality(model, test_loader, modality)
            ablation[modality] = {
                "rmse_with_modality_masked": compute_rmse(m_preds, m_targets),
                "r2_with_modality_masked": compute_r2(m_preds, m_targets),
                "rmse_degradation": compute_rmse(m_preds, m_targets) - test_rmse,
            }
            logger.info(
                "[%s] Ablation %s masque : RMSE=%.3f (degradation=%+.3f)",
                variant, modality, ablation[modality]["rmse_with_modality_masked"],
                ablation[modality]["rmse_degradation"],
            )

    plots_dir = Path(params["paths"]["reports_dir"]) / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(5, 5))
    plt.scatter(targets, preds, alpha=0.6, s=20, color="#1b4332")
    lims = [min(targets.min(), preds.min()), max(targets.max(), preds.max())]
    plt.plot(lims, lims, "--", color="#999", linewidth=1)
    plt.xlabel("Rendement reel (bu/acre)")
    plt.ylabel("Rendement predit (bu/acre)")
    plt.title(f"{variant} : predit vs reel (test, RMSE={test_rmse:.1f})")
    plt.tight_layout()
    plt.savefig(plots_dir / f"{variant}_pred_vs_actual.png", dpi=110)
    plt.close()

    plt.figure(figsize=(5, 3.5))
    residuals = preds - targets
    plt.hist(residuals, bins=15, color="#52b788")
    plt.xlabel("Erreur (predit - reel, bu/acre)")
    plt.title(f"{variant} : distribution des erreurs (test)")
    plt.tight_layout()
    plt.savefig(plots_dir / f"{variant}_residuals.png", dpi=110)
    plt.close()

    metrics = {
        "variant": variant,
        "n_test": len(targets),
        "n_params": sum(p.numel() for p in model.parameters()),
        "test_rmse": test_rmse,
        "test_r2": test_r2,
        "ablation_modality_masked": ablation,
    }
    out_path = Path(params["paths"]["reports_dir"]) / f"metrics_{variant}.json"
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info("Metriques ecrites : %s", out_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True, help="Nom du modele (dossier models/<variant>/)")
    args = parser.parse_args()
    run(args.variant)
