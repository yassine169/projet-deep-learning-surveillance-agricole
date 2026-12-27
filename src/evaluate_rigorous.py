"""Tache 5, Partie A : protocole d'evaluation rigoureux.

Un simple "le RMSE de mon modele est 14.9" ne suffit pas pour prouver scientifiquement
qu'un modele est meilleur qu'un autre : il faut une incertitude (intervalle de confiance)
et un test statistique. Ce script calcule, pour chaque modele deja entraine :
- un intervalle de confiance a 95% du RMSE/R2 par "bootstrap" (on re-tire au hasard, avec
  remise, plusieurs fois les exemples de test et on recalcule la metrique a chaque fois,
  ce qui donne une idee de combien le chiffre pourrait varier avec un autre echantillon) ;
- un test de Wilcoxon qui compare deux modeles sur les memes graines d'entrainement, pour
  dire si la difference observee est statistiquement significative ou pourrait n'etre que
  du hasard ;
- une petite analyse qualitative des pires erreurs de prediction.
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
from src.evaluate import predict
from src.evaluation.statistical_tests import (
    bootstrap_metric_ci,
    compute_r2,
    compute_rmse,
    wilcoxon_paired_scores,
)
from src.models.multimodal import MultimodalModel, load_model_config

STAGE = "evaluate_rigorous"


def load_best_model_predictions(variant: str, params: dict) -> tuple[np.ndarray, np.ndarray]:
    """Recharge un modele deja entraine (poids sauvegardes dans `models/<variant>/`) et
    fait les predictions sur l'ensemble de test, pour pouvoir ensuite calculer les
    statistiques dessus (bootstrap, Wilcoxon...)."""
    model_dir = Path("models") / variant
    model_cfg = load_model_config(model_dir / "model_config.yaml")
    county_vocab = load_county_vocab(model_dir / "county_vocab.json")
    norm_stats_path = Path(params["paths"]["processed_dir"]) / "normalization_stats.json"

    test_ds = MultimodalDataset(params["paths"]["test_csv"], norm_stats_path, county_vocab, model_cfg["modalities"])
    test_loader = DataLoader(test_ds, batch_size=len(test_ds), shuffle=False, collate_fn=collate_fn)

    model = MultimodalModel(model_cfg, len(county_vocab))
    model.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu"))

    preds, targets = predict(model, test_loader)
    return preds, targets


def error_analysis(variant: str, preds: np.ndarray, targets: np.ndarray, test_csv: str, top_n: int = 8) -> dict:
    """Analyse d'erreurs qualitative (Tache 5, A.5) : identifie les `top_n` pires
    predictions (plus grand ecart absolu entre vraie valeur et prediction) et verifie si
    elles sont liees a une modalite de mauvaise qualite -- ici, le NDVI manquant (a cause
    des nuages, cf. Tache 3)."""
    import pandas as pd

    df = pd.read_csv(test_csv, dtype={"fips": str}).reset_index(drop=True)
    assert len(df) == len(preds), "Ordre test.csv / predictions desynchronise"

    residuals = preds - targets
    df = df.assign(
        y_true=targets,
        y_pred=preds,
        residual=residuals,
        abs_residual=np.abs(residuals),
        ndvi_missing=df[[c for c in df.columns if c.startswith("ndvi_")]].isna().all(axis=1),
    )
    worst = df.sort_values("abs_residual", ascending=False).head(top_n)
    cols = ["fips", "county_name", "year", "y_true", "y_pred", "residual", "ndvi_missing"]
    worst_records = worst[cols].round(2).to_dict(orient="records")

    ndvi_missing_mean_abs_err = float(df.loc[df["ndvi_missing"], "abs_residual"].mean()) if df["ndvi_missing"].any() else None
    ndvi_present_mean_abs_err = float(df.loc[~df["ndvi_missing"], "abs_residual"].mean())

    return {
        "variant": variant,
        "worst_predictions": worst_records,
        "mean_abs_error_when_ndvi_missing": ndvi_missing_mean_abs_err,
        "mean_abs_error_when_ndvi_present": ndvi_present_mean_abs_err,
        "n_ndvi_missing_in_test": int(df["ndvi_missing"].sum()),
        "interpretation": (
            "Pas assez d'exemples a NDVI manquant dans le test pour conclure statistiquement"
            if df["ndvi_missing"].sum() < 5
            else "Comparer les deux moyennes d'erreur absolue ci-dessus"
        ),
    }


def run(config_path: str = "configs/params.yaml") -> None:
    """Point d'entree de l'etape DVC `evaluate_rigorous` : calcule l'intervalle de
    confiance bootstrap de chaque modele, compare `fusion_retenue` au meilleur modele
    unimodal et a `fusion_simple` avec un test de Wilcoxon, fait l'analyse d'erreurs, et
    sauvegarde tout dans `reports/statistical_analysis.json` + un graphique."""
    params = load_params(config_path)
    logger = get_logger(STAGE, params)
    reports_dir = Path(params["paths"]["reports_dir"])
    variants = params["train"]["variants"]

    bootstrap_results = {}
    seed_scores = {}
    for variant in variants:
        preds, targets = load_best_model_predictions(variant, params)
        rmse_ci = bootstrap_metric_ci(preds, targets, metric_fn=compute_rmse, seed=0)
        r2_ci = bootstrap_metric_ci(preds, targets, metric_fn=compute_r2, seed=0)
        bootstrap_results[variant] = {"rmse": rmse_ci, "r2": r2_ci}
        logger.info(
            "[%s] RMSE test=%.3f IC95%%=[%.3f, %.3f]",
            variant, rmse_ci["point_estimate"], rmse_ci["ci_lower"], rmse_ci["ci_upper"],
        )

        seeds_summary = json.loads((reports_dir / f"train_{variant}_seeds.json").read_text(encoding="utf-8"))
        seed_scores[variant] = [s["test_rmse"] for s in seeds_summary["seeds"]]

    best_unimodal = min(
        (v for v in variants if v.startswith("unimodal")),
        key=lambda v: np.mean(seed_scores[v]),
    )

    wilcoxon_results = {
        "fusion_retenue_vs_best_unimodal": wilcoxon_paired_scores(
            seed_scores["fusion_retenue"], seed_scores[best_unimodal], "fusion_retenue", best_unimodal
        ),
        "fusion_retenue_vs_fusion_simple": wilcoxon_paired_scores(
            seed_scores["fusion_retenue"], seed_scores["fusion_simple"], "fusion_retenue", "fusion_simple"
        ),
    }

    preds_fr, targets_fr = load_best_model_predictions("fusion_retenue", params)
    error_report = error_analysis("fusion_retenue", preds_fr, targets_fr, params["paths"]["test_csv"])

    output = {
        "bootstrap_ci_95pct": bootstrap_results,
        "wilcoxon_tests": wilcoxon_results,
        "error_analysis_fusion_retenue": error_report,
        "n_seeds": len(seed_scores["fusion_retenue"]),
    }
    out_path = reports_dir / "statistical_analysis.json"
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Analyse statistique ecrite : %s", out_path)

    plots_dir = reports_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    names = list(bootstrap_results.keys())
    means = [bootstrap_results[v]["rmse"]["point_estimate"] for v in names]
    lowers = [bootstrap_results[v]["rmse"]["point_estimate"] - bootstrap_results[v]["rmse"]["ci_lower"] for v in names]
    uppers = [bootstrap_results[v]["rmse"]["ci_upper"] - bootstrap_results[v]["rmse"]["point_estimate"] for v in names]

    plt.figure(figsize=(7, 4))
    plt.bar(names, means, yerr=[lowers, uppers], color="#2d6a4f", capsize=4)
    plt.ylabel("RMSE test (bu/acre), IC 95% bootstrap")
    plt.title("Comparaison des modeles avec intervalles de confiance (Tache 5)")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(plots_dir / "bootstrap_ci_rmse.png", dpi=110)
    plt.close()


if __name__ == "__main__":
    run()
