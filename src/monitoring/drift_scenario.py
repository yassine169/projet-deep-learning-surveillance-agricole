"""Simule un flux de donnees de production qui derive progressivement (Tache 6, Partie D.3) :
on prend le vrai jeu de test et on lui applique, batch par batch, un decalage de plus en plus
fort sur la meteo (+ des NDVI de plus en plus souvent manquants), pour verifier que nos outils de
detection de derive (Tache 3) sonnent bien l'alerte au bon moment."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
from scipy.stats import ks_2samp

matplotlib.use("Agg")  # pas d'interface graphique : on sauvegarde juste les figures dans un fichier
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from detect_drift import KS_PVALUE_THRESHOLD, compare_numeric  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.dataset import NDVI_COLUMNS, WEATHER_COLUMNS, MultimodalDataset, collate_fn  # noqa: E402
from src.evaluation.statistical_tests import compute_rmse  # noqa: E402
from src.serving.model_loader import load_production_model  # noqa: E402

STAGE = "drift_scenario"
N_BATCHES = 6  # nombre de "paquets" de donnees simulant des arrivees successives dans le temps
BATCH_SIZE = 20  # nombre de lignes par paquet
RNG_SEED = 42

# Decalage PROGRESSIF et documente (pas aleatoire) : simule un rechauffement/une
# intensification des precipitations au fil du temps -- scenario choisi car la meteo est deja
# identifiee (Tache 5) comme la modalite la plus fragile et la plus influente du modele.
TEMP_SHIFT_PER_BATCH = [0.0, 0.5, 1.0, 1.5, 2.5, 4.0]
RAINFALL_MULT_PER_BATCH = [1.0, 1.02, 1.05, 1.1, 1.2, 1.4]
NDVI_MISSING_FRACTION_PER_BATCH = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7]


def _build_batch(test_df: pd.DataFrame, batch_idx: int, rng: np.random.Generator) -> pd.DataFrame:
    """Construit UN paquet de donnees "de production" en piochant des lignes au hasard dans le
    test, puis en leur appliquant le decalage prevu pour ce numero de batch (temperature plus
    chaude, pluie plus forte, de plus en plus de NDVI manquants)."""
    batch = test_df.sample(n=BATCH_SIZE, replace=True, random_state=int(rng.integers(0, 1_000_000))).copy()
    batch["avg_temp_nasa"] = batch["avg_temp_nasa"] + TEMP_SHIFT_PER_BATCH[batch_idx]
    batch["rainfall_mm_nasa"] = batch["rainfall_mm_nasa"] * RAINFALL_MULT_PER_BATCH[batch_idx]

    # Efface volontairement le NDVI d'une partie des lignes (simule des nuages qui empechent
    # la mesure satellite) -- la fraction augmente avec le temps.
    missing_fraction = NDVI_MISSING_FRACTION_PER_BATCH[batch_idx]
    n_missing = int(round(missing_fraction * len(batch)))
    if n_missing > 0:
        missing_idx = rng.choice(batch.index, size=n_missing, replace=False)
        batch.loc[missing_idx, NDVI_COLUMNS] = np.nan
    return batch


def _predict_and_score(served, batch_df: pd.DataFrame, tmp_dir: Path, batch_idx: int) -> dict:
    """Fait predire le modele sur un paquet de donnees et calcule le RMSE de ce paquet par
    rapport aux vraies valeurs (utile seulement pour suivre si la performance se degrade)."""
    batch_csv = tmp_dir / f"batch_{batch_idx}.csv"
    batch_df.to_csv(batch_csv, index=False)
    norm_stats_path = Path("data/processed/normalization_stats.json")
    ds = MultimodalDataset(batch_csv, norm_stats_path, served.county_vocab, served.model_cfg["modalities"])
    batch_tensor = collate_fn([ds[i] for i in range(len(ds))])
    with torch.no_grad():
        preds = served.model(batch_tensor["inputs"], batch_tensor["mask"]).numpy()
    targets = batch_tensor["y"].numpy()
    return {
        "rmse": round(compute_rmse(preds, targets), 4),
        "pred_mean": round(float(preds.mean()), 4),
        "pred_std": round(float(preds.std()), 4),
        "raw_predictions": preds,
    }


def run(config_path: str = "configs/params.yaml", tmp_dir: str = ".monitoring_tmp") -> None:
    """Boucle principale du scenario : genere les `N_BATCHES` paquets de donnees avec un decalage
    croissant, verifie a chaque fois si le test statistique detecte une derive par rapport au
    train (la reference), et enregistre a quel batch l'alerte se declenche pour la premiere fois."""
    served = load_production_model(config_path)
    train_df = pd.read_csv("data/processed/train.csv", dtype={"fips": str})
    test_df = pd.read_csv("data/processed/test.csv", dtype={"fips": str})
    Path(tmp_dir).mkdir(parents=True, exist_ok=True)
    reference_pred = _predict_and_score(served, train_df, Path(tmp_dir), -1)

    rng = np.random.default_rng(RNG_SEED)

    batches_report = []
    first_alert_batch = None
    for batch_idx in range(N_BATCHES):
        batch_df = _build_batch(test_df, batch_idx, rng)
        # Test de Kolmogorov-Smirnov : compare la distribution de la meteo du batch simule a
        # celle du train (la reference) -- si elles different trop, "drift_detected" = True.
        numeric_drift = compare_numeric(train_df, batch_df, WEATHER_COLUMNS)
        any_drift = any(r["drift_detected"] for r in numeric_drift.values())
        if any_drift and first_alert_batch is None:
            first_alert_batch = batch_idx

        scoring = _predict_and_score(served, batch_df, Path(tmp_dir), batch_idx)
        actual_missing_ndvi_fraction = round(
            float(batch_df[NDVI_COLUMNS].isna().all(axis=1).mean()), 4
        )
        pred_ks_stat, pred_ks_pvalue = ks_2samp(reference_pred["raw_predictions"], scoring["raw_predictions"])

        batches_report.append({
            "batch_idx": batch_idx,
            "temp_shift_applied": TEMP_SHIFT_PER_BATCH[batch_idx],
            "rainfall_mult_applied": RAINFALL_MULT_PER_BATCH[batch_idx],
            "numeric_drift": numeric_drift,
            "any_drift_detected": any_drift,
            "missing_ndvi_fraction": actual_missing_ndvi_fraction,
            "model_predictions": {k: v for k, v in scoring.items() if k != "raw_predictions"},
            "prediction_drift_vs_reference": {
                "ks_pvalue": round(float(pred_ks_pvalue), 4),
                "drift_detected": bool(pred_ks_pvalue < KS_PVALUE_THRESHOLD),
                "mean_shift": round(scoring["pred_mean"] - reference_pred["pred_mean"], 4),
            },
        })

    output = {
        "reference": "data/processed/train.csv",
        "production_stream": "echantillons reequilibres de data/processed/test.csv avec decalage progressif applique (voir docs/inputs/tache6_enonce.md, adaptation D.2/D.3)",
        "reference_predictions": {k: v for k, v in reference_pred.items() if k != "raw_predictions"},
        "alert_threshold_ks_pvalue": KS_PVALUE_THRESHOLD,
        "alert_justification": (
            "Seuil p<0.05 (standard pour un test de Kolmogorov-Smirnov, deja utilise par "
            "scripts/detect_drift.py en Tache 3) -- premiere alerte des qu'au moins une variable "
            "meteo derive significativement par rapport a la reference (train)."
        ),
        "first_batch_with_alert": first_alert_batch,
        "caveat_prediction_drift": (
            "La derive des PREDICTIONS (KS sur les predictions brutes) compare train (comtes "
            "connus) a un echantillon de test (comtes tous 'inconnus', split par entite, Tache 3) "
            "-- un ecart de distribution des predictions existe donc deja au batch 0 (sans aucun "
            "decalage applique), independamment de toute derive reelle. A lire comme un signal "
            "complementaire, pas une preuve isolee de derive -- la derive des FEATURES (KS sur "
            "avg_temp_nasa/rainfall_mm_nasa ci-dessus) est le signal primaire, non confondu par "
            "cet effet architectural."
        ),
        "batches": batches_report,
        "conclusion": (
            f"Alerte declenchee des le batch {first_alert_batch} (sur {N_BATCHES})"
            if first_alert_batch is not None
            else "Aucune derive significative detectee sur les batches simules"
        ),
    }

    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)
    out_path = reports_dir / "drift_scenario.json"
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")

    plots_dir = reports_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 7), sharex=True)
    batch_idxs = [b["batch_idx"] for b in batches_report]
    temp_pvalues = [b["numeric_drift"]["avg_temp_nasa"]["p_value"] for b in batches_report]
    rainfall_pvalues = [b["numeric_drift"]["rainfall_mm_nasa"]["p_value"] for b in batches_report]
    rmses = [b["model_predictions"]["rmse"] for b in batches_report]

    ax1.plot(batch_idxs, temp_pvalues, marker="o", label="avg_temp_nasa (p-value KS)")
    ax1.plot(batch_idxs, rainfall_pvalues, marker="o", label="rainfall_mm_nasa (p-value KS)")
    ax1.axhline(KS_PVALUE_THRESHOLD, color="red", linestyle="--", label=f"seuil alerte ({KS_PVALUE_THRESHOLD})")
    ax1.set_ylabel("p-value (KS)")
    ax1.legend(fontsize=8)
    ax1.set_title("Derive detectee par batch simule (Tache 6, Partie D)")

    ax2.plot(batch_idxs, rmses, marker="o", color="darkorange")
    ax2.set_ylabel("RMSE (bu/acre)")
    ax2.set_xlabel("Batch simule (temps croissant)")

    plt.tight_layout()
    plt.savefig(plots_dir / "drift_scenario.png", dpi=110)
    plt.close()

    print(json.dumps({"first_batch_with_alert": first_alert_batch, "conclusion": output["conclusion"]}, ensure_ascii=False))


if __name__ == "__main__":
    run()
