"""Script d'evaluation (Tache 4, Partie E) : recharge un modele deja entraine
(models/<variant>/model.pt) et calcule ses metriques finales sur l'ensemble de
test, ainsi qu'une mini-etude d'ablation (performance quand une modalite est
masquee au moment du test).

Usage : python -m src.evaluate --variant <variant>
"""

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
    """Fait passer tout le DataLoader dans le modele (mode evaluation) et renvoie
    les predictions et les vraies valeurs, cote a cote."""
    model.eval()
    all_preds, all_targets = [], []
    for batch in loader:
        preds = model(batch["inputs"], batch["mask"])
        all_preds.append(preds.numpy())
        all_targets.append(batch["y"].numpy())
    return np.concatenate(all_preds), np.concatenate(all_targets)


@torch.no_grad()
def predict_with_masked_modality(model: MultimodalModel, loader: DataLoader, masked_modality: str):
    """Comme predict(), mais en forcant le masque d'une modalite donnee a 0 pour
    TOUT le test -- simule le cas ou cette modalite serait completement absente,
    pour mesurer a quel point le modele en depend (mini-ablation, Tache 4/5)."""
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
    """Point d'entree de l'etape DVC `evaluate` : charge le modele sauvegarde pour
    `variant`, calcule RMSE/R^2 de test, l'impact du masquage de chaque modalite,
    les figures predit-vs-reel et des residus, et ecrit reports/metrics_<variant>.json."""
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

    # Pour chaque modalite utilisee par ce modele (si plusieurs), on mesure de
    # combien le RMSE se degrade si cette modalite est completement masquee au test.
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

    # Figure 1 : rendement predit vs rendement reel (plus les points sont proches
    # de la diagonale pointillee, meilleure est la prediction).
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

    # Figure 2 : distribution des erreurs (predit - reel) -- devrait etre centree
    # autour de zero si le modele n'est pas systematiquement biaise.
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
