"""Calcule les metriques de reference du modele servi (RMSE, R2, intervalle de confiance), pour
que l'API puisse les exposer dans /model-info et estimer une incertitude dans chaque reponse
de /predict (champ `rmse_95ci_bu_acre`)."""

from __future__ import annotations

from pathlib import Path

import torch

from src.data.dataset import MultimodalDataset, collate_fn
from src.evaluation.statistical_tests import bootstrap_metric_ci, compute_r2, compute_rmse
from src.serving.model_loader import ServedModel


def compute_reference_metrics(served: ServedModel, test_csv: str = "data/processed/test.csv") -> dict:
    """Calculees UNE fois au demarrage du service, sur le modele reellement charge (pas un
    chiffre fige dans un fichier qui pourrait devenir perime si le registre change de
    version production) -- reutilise les fonctions de la Tache 5 Partie A."""
    # Recharge le jeu de test (meme fichier qu'a l'entrainement) et fait une passe avant complete
    # pour obtenir les predictions du modele actuellement servi.
    norm_stats_path = Path("data/processed/normalization_stats.json")
    ds = MultimodalDataset(test_csv, norm_stats_path, served.county_vocab, served.model_cfg["modalities"])
    batch = collate_fn([ds[i] for i in range(len(ds))])

    with torch.no_grad():
        preds = served.model(batch["inputs"], batch["mask"]).numpy()
    targets = batch["y"].numpy()

    # Intervalle de confiance a 95% du RMSE calcule par bootstrap (rejoue le calcul plusieurs
    # fois sur des echantillons tires avec remise, pour estimer l'incertitude -- Tache 5, Partie A).
    rmse_ci = bootstrap_metric_ci(preds, targets, metric_fn=compute_rmse)
    r2_point = compute_r2(preds, targets)
    half_width = round((rmse_ci["ci_upper"] - rmse_ci["ci_lower"]) / 2, 4)

    return {
        "n_test": len(targets),
        "test_rmse": rmse_ci["point_estimate"],
        "test_rmse_ci95_lower": rmse_ci["ci_lower"],
        "test_rmse_ci95_upper": rmse_ci["ci_upper"],
        "test_rmse_ci95_halfwidth": half_width,
        "test_r2": round(r2_point, 4),
    }
