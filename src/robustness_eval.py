"""Tache 5, Partie D : robustesse -- le modele tient-il encore la route quand les donnees
ne sont pas parfaites ?

En production, les donnees reelles ne sont jamais aussi propres qu'a l'entrainement : une
modalite peut manquer, etre bruitee, ou meme etre associee par erreur au mauvais exemple.
Ce script simule volontairement ces problemes (sur une COPIE des donnees de test, jamais
sur le fichier original) et mesure de combien le RMSE se degrade a chaque fois, pour
verifier que la fusion choisie reste utilisable meme en conditions imparfaites.
"""

from __future__ import annotations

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
from src.evaluation.statistical_tests import compute_rmse
from src.models.multimodal import MultimodalModel, load_model_config

STAGE = "robustness_eval"
RNG_SEED = 123


def load_model(variant: str):
    """Recharge une variante de modele deja entrainee (architecture + poids + vocabulaire
    des comtes) depuis le dossier `models/<variant>/`."""
    model_dir = Path("models") / variant
    model_cfg = load_model_config(model_dir / "model_config.yaml")
    county_vocab = load_county_vocab(model_dir / "county_vocab.json")
    model = MultimodalModel(model_cfg, len(county_vocab))
    model.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu"))
    model.eval()
    return model, model_cfg, county_vocab


def make_loader(params: dict, model_cfg: dict, county_vocab: dict) -> DataLoader:
    """Construit un DataLoader qui charge TOUT l'ensemble de test en un seul batch
    (pratique pour pouvoir appliquer facilement des perturbations dessus)."""
    norm_stats_path = Path(params["paths"]["processed_dir"]) / "normalization_stats.json"
    ds = MultimodalDataset(params["paths"]["test_csv"], norm_stats_path, county_vocab, model_cfg["modalities"])
    return DataLoader(ds, batch_size=len(ds), shuffle=False, collate_fn=collate_fn)


@torch.no_grad()
def predict_with_missing_rate(model, loader, modality: str, missing_rate: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Masque aleatoirement `missing_rate` des exemples pour `modality` (Partie D.1)."""
    all_preds, all_targets = [], []
    for batch in loader:
        mask = dict(batch["mask"])
        n = mask[modality].shape[0]
        drop = torch.tensor(rng.random(n) < missing_rate, dtype=torch.float32)
        mask[modality] = mask[modality] * (1 - drop)
        preds = model(batch["inputs"], mask)
        all_preds.append(preds.numpy())
        all_targets.append(batch["y"].numpy())
    return np.concatenate(all_preds), np.concatenate(all_targets)


@torch.no_grad()
def predict_with_noise(model, loader, modality: str, noise_std_frac: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Ajoute un bruit gaussien d'ecart-type `noise_std_frac` * ecart-type des features
    (deja normalisees) a la modalite donnee (Partie D.2)."""
    all_preds, all_targets = [], []
    for batch in loader:
        inputs = {k: v.clone() for k, v in batch["inputs"].items()}
        if modality in inputs and noise_std_frac > 0:
            noise = torch.tensor(rng.normal(0, noise_std_frac, size=inputs[modality].shape), dtype=torch.float32)
            inputs[modality] = inputs[modality] + noise
        preds = model(inputs, batch["mask"])
        all_preds.append(preds.numpy())
        all_targets.append(batch["y"].numpy())
    return np.concatenate(all_preds), np.concatenate(all_targets)


@torch.no_grad()
def predict_with_outliers(model, loader, modality: str, outlier_rate: float, magnitude: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Remplace une fraction `outlier_rate` des exemples par une valeur aberrante
    (`magnitude` ecarts-types) sur la modalite donnee -- valeurs aberrantes tabulaires
    (Partie D.2, equivalent tabulaire du bruit/occlusion image/texte/audio du PDF)."""
    all_preds, all_targets = [], []
    for batch in loader:
        inputs = {k: v.clone() for k, v in batch["inputs"].items()}
        if modality in inputs and outlier_rate > 0:
            n = inputs[modality].shape[0]
            is_outlier = torch.tensor(rng.random(n) < outlier_rate)
            inputs[modality][is_outlier] = magnitude
        preds = model(inputs, batch["mask"])
        all_preds.append(preds.numpy())
        all_targets.append(batch["y"].numpy())
    return np.concatenate(all_preds), np.concatenate(all_targets)


@torch.no_grad()
def predict_with_shuffled_modality(model, loader, modality: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Associe volontairement la modalite donnee a un AUTRE exemple du batch (permutation
    aleatoire), creant une incoherence entre modalites (Partie D.3)."""
    all_preds, all_targets = [], []
    for batch in loader:
        inputs = {k: v.clone() for k, v in batch["inputs"].items()}
        n = inputs[modality].shape[0]
        perm = torch.tensor(rng.permutation(n))
        inputs[modality] = inputs[modality][perm]
        preds = model(inputs, batch["mask"])
        all_preds.append(preds.numpy())
        all_targets.append(batch["y"].numpy())
    return np.concatenate(all_preds), np.concatenate(all_targets)


def run(config_path: str = "configs/params.yaml") -> None:
    """Point d'entree de l'etape DVC `robustness` : teste `fusion_retenue` contre 4 types
    de perturbations (D.1 modalites manquantes, D.2 bruit/valeurs aberrantes, D.3
    incoherence entre modalites), compare aux modeles unimodaux de reference, trace les
    courbes performance-vs-intensite, et ecrit tout dans `reports/robustness_report.json`."""
    params = load_params(config_path)
    logger = get_logger(STAGE, params)
    reports_dir = Path(params["paths"]["reports_dir"])
    plots_dir = reports_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RNG_SEED)

    model, model_cfg, county_vocab = load_model("fusion_retenue")
    loader = make_loader(params, model_cfg, county_vocab)
    modalities = model_cfg["modalities"]

    unimodal_by_modality = {"weather": "unimodal_weather", "ndvi": "unimodal_ndvi", "county": "unimodal_county"}
    unimodal_rmse = {}
    for m, variant in unimodal_by_modality.items():
        u_model, u_cfg, u_vocab = load_model(variant)
        u_loader = make_loader(params, u_cfg, u_vocab)
        with torch.no_grad():
            preds_list, targets_list = [], []
            for batch in u_loader:
                preds_list.append(u_model(batch["inputs"], batch["mask"]).numpy())
                targets_list.append(batch["y"].numpy())
        unimodal_rmse[m] = compute_rmse(np.concatenate(preds_list), np.concatenate(targets_list))

    # --- D.1 : taux de modalite manquante ---
    missing_rates = [0.0, 0.25, 0.5, 1.0]
    missing_curve = {m: [] for m in modalities}
    for m in modalities:
        for rate in missing_rates:
            preds, targets = predict_with_missing_rate(model, loader, m, rate, rng)
            rmse = compute_rmse(preds, targets)
            missing_curve[m].append(rmse)
            logger.info("[D.1] modalite=%s taux_manquant=%.0f%% RMSE=%.3f", m, rate * 100, rmse)

    plt.figure(figsize=(6, 4))
    for m in modalities:
        plt.plot([r * 100 for r in missing_rates], missing_curve[m], marker="o", label=m)
    for m, rmse in unimodal_rmse.items():
        plt.axhline(rmse, linestyle="--", alpha=0.4, label=f"unimodal_{m} (reference)")
    plt.xlabel("Taux de modalite manquante (%)")
    plt.ylabel("RMSE test (bu/acre)")
    plt.title("fusion_retenue : robustesse aux modalites manquantes (Partie D.1)")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(plots_dir / "robustness_missing_modality.png", dpi=110)
    plt.close()

    # --- D.2 : bruit et valeurs aberrantes ---
    noise_levels = [0.0, 0.5, 1.0, 2.0, 4.0]
    noise_curve = {m: [] for m in ["weather", "ndvi"] if m in modalities}
    for m in noise_curve:
        for level in noise_levels:
            preds, targets = predict_with_noise(model, loader, m, level, rng)
            rmse = compute_rmse(preds, targets)
            noise_curve[m].append(rmse)
            logger.info("[D.2 bruit] modalite=%s intensite=%.1fx RMSE=%.3f", m, level, rmse)

    outlier_rates = [0.0, 0.1, 0.25, 0.5]
    outlier_curve = {m: [] for m in ["weather", "ndvi"] if m in modalities}
    for m in outlier_curve:
        for rate in outlier_rates:
            preds, targets = predict_with_outliers(model, loader, m, rate, magnitude=6.0, rng=rng)
            rmse = compute_rmse(preds, targets)
            outlier_curve[m].append(rmse)
            logger.info("[D.2 aberrant] modalite=%s taux=%.0f%% RMSE=%.3f", m, rate * 100, rmse)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for m, vals in noise_curve.items():
        axes[0].plot(noise_levels, vals, marker="o", label=m)
    axes[0].set_xlabel("Bruit gaussien (x ecart-type normalise)")
    axes[0].set_ylabel("RMSE test (bu/acre)")
    axes[0].set_title("D.2a : bruit additif")
    axes[0].legend()
    for m, vals in outlier_curve.items():
        axes[1].plot([r * 100 for r in outlier_rates], vals, marker="o", label=m)
    axes[1].set_xlabel("Taux de valeurs aberrantes (%)")
    axes[1].set_title("D.2b : valeurs aberrantes (6 ecarts-types)")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "robustness_noise_outliers.png", dpi=110)
    plt.close()

    # --- D.3 : incoherence entre modalites ---
    inconsistency = {}
    baseline_preds, baseline_targets = [], []
    with torch.no_grad():
        for batch in loader:
            baseline_preds.append(model(batch["inputs"], batch["mask"]).numpy())
            baseline_targets.append(batch["y"].numpy())
    baseline_preds = np.concatenate(baseline_preds)
    baseline_targets = np.concatenate(baseline_targets)
    baseline_rmse = compute_rmse(baseline_preds, baseline_targets)

    for m in modalities:
        preds, targets = predict_with_shuffled_modality(model, loader, m, rng)
        rmse = compute_rmse(preds, targets)
        corr_with_shuffled = float(np.corrcoef(preds, baseline_preds)[0, 1])
        inconsistency[m] = {
            "rmse_with_modality_shuffled": round(rmse, 4),
            "rmse_degradation_vs_coherent": round(rmse - baseline_rmse, 4),
            "correlation_preds_vs_coherent_preds": round(corr_with_shuffled, 4),
            "interpretation": (
                "Forte degradation + faible correlation => le modele SUIT cette modalite melangee"
                if (rmse - baseline_rmse) > 2 and corr_with_shuffled < 0.5
                else "Degradation limitee => le modele ne depend pas fortement de cette modalite seule"
            ),
        }
        logger.info("[D.3] modalite=%s melangee : RMSE=%.3f (degradation=%+.3f)", m, rmse, rmse - baseline_rmse)

    output = {
        "baseline_test_rmse": round(baseline_rmse, 4),
        "unimodal_reference_rmse": {k: round(v, 4) for k, v in unimodal_rmse.items()},
        "D1_missing_modality_rates_pct": [r * 100 for r in missing_rates],
        "D1_rmse_by_modality": {m: [round(v, 4) for v in vals] for m, vals in missing_curve.items()},
        "D2_noise_levels": noise_levels,
        "D2_rmse_by_modality_noise": {m: [round(v, 4) for v in vals] for m, vals in noise_curve.items()},
        "D2_outlier_rates_pct": [r * 100 for r in outlier_rates],
        "D2_rmse_by_modality_outliers": {m: [round(v, 4) for v in vals] for m, vals in outlier_curve.items()},
        "D3_modality_inconsistency": inconsistency,
    }
    out_path = reports_dir / "robustness_report.json"
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Rapport de robustesse ecrit : %s", out_path)


if __name__ == "__main__":
    run()
