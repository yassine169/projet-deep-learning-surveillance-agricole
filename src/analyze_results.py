from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import load_params
from src.common.logging_utils import get_logger

STAGE = "analyze_results"

MODALITY_LABELS = {
    "unimodal_weather": "meteo",
    "unimodal_ndvi": "ndvi",
    "unimodal_county": "comte",
    "fusion_simple": "comte+meteo+ndvi",
    "fusion_retenue": "comte+meteo+ndvi",
}


def load_variant_data(reports_dir: Path, variant: str) -> tuple[dict, dict]:
    train_summary = json.loads((reports_dir / f"train_{variant}_seeds.json").read_text(encoding="utf-8"))
    metrics = json.loads((reports_dir / f"metrics_{variant}.json").read_text(encoding="utf-8"))
    return train_summary, metrics


def detect_overfitting(history: list[dict], tail_fraction: float = 0.3) -> dict:
    if len(history) < 10:
        return {"overfitting_suspected": False, "reason": "trop peu d'epoques pour conclure"}
    tail_n = max(3, int(len(history) * tail_fraction))
    tail = history[-tail_n:]
    train_trend = tail[-1]["train_loss"] - tail[0]["train_loss"]
    val_trend = tail[-1]["val_rmse"] - tail[0]["val_rmse"]
    overfitting = train_trend < 0 and val_trend > 0
    return {
        "overfitting_suspected": bool(overfitting),
        "train_loss_trend_last_epochs": round(train_trend, 5),
        "val_rmse_trend_last_epochs": round(val_trend, 5),
        "reason": (
            "perte train continue de baisser pendant que le RMSE val remonte"
            if overfitting
            else "pas de divergence train/val detectee sur la fin de l'entrainement"
        ),
    }


def run(config_path: str = "configs/params.yaml") -> None:
    params = load_params(config_path)
    logger = get_logger(STAGE, params)
    reports_dir = Path(params["paths"]["reports_dir"])
    variants = params["train"]["variants"]

    rows = []
    analysis = {"per_variant": {}}
    for variant in variants:
        train_summary, metrics = load_variant_data(reports_dir, variant)
        rows.append(
            {
                "Modele": variant,
                "Modalites": MODALITY_LABELS.get(variant, variant),
                "RMSE_test_mean": round(train_summary["test_rmse_mean"], 3),
                "RMSE_test_std": round(train_summary["test_rmse_std"], 3),
                "R2_test_mean": round(train_summary["test_r2_mean"], 3),
                "R2_test_std": round(train_summary["test_r2_std"], 3),
                "Nb_parametres": train_summary["n_params"],
                "Temps_epoque_s": train_summary["avg_epoch_time_s"],
            }
        )
        analysis["per_variant"][variant] = {
            "overfitting": detect_overfitting(train_summary["best_seed_history"]),
            "ablation_modality_masked": metrics.get("ablation_modality_masked", {}),
        }

    results_df = pd.DataFrame(rows)
    results_df.to_csv(reports_dir / "results_table.csv", index=False)
    logger.info("Tableau comparatif ecrit : %s", reports_dir / "results_table.csv")

    unimodal_rows = results_df[results_df["Modele"].str.startswith("unimodal")]
    best_unimodal = unimodal_rows.loc[unimodal_rows["RMSE_test_mean"].idxmin()]
    fusion_simple = results_df[results_df["Modele"] == "fusion_simple"].iloc[0]
    fusion_retenue = results_df[results_df["Modele"] == "fusion_retenue"].iloc[0]

    def _delta_summary(a: pd.Series, b: pd.Series, name_a: str, name_b: str) -> dict:
        delta = round(float(a["RMSE_test_mean"] - b["RMSE_test_mean"]), 4)
        combined_std = round(float(a["RMSE_test_std"] + b["RMSE_test_std"]), 4)
        return {
            "comparaison": f"{name_a} (RMSE={a['RMSE_test_mean']}) vs {name_b} (RMSE={b['RMSE_test_mean']})",
            "delta_rmse": delta,
            "combined_std": combined_std,
            "delta_depasse_les_ecarts_types": bool(abs(delta) > combined_std),
            "interpretation": (
                f"{name_a} fait mieux que {name_b}" if delta < 0 else f"{name_a} fait moins bien que {name_b}"
            ) + (" (difference plus grande que les ecarts-types combines)"
                 if abs(delta) > combined_std else " (difference du meme ordre que la variabilite entre graines)"),
        }

    analysis["gain_fusion_vs_meilleur_unimodal"] = _delta_summary(
        fusion_retenue, best_unimodal, "fusion_retenue", f"meilleur unimodal ({best_unimodal['Modele']})"
    )
    analysis["fusion_retenue_vs_fusion_simple"] = {
        **_delta_summary(fusion_retenue, fusion_simple, "fusion_retenue", "fusion_simple"),
        "surcout_parametres": int(fusion_retenue["Nb_parametres"] - fusion_simple["Nb_parametres"]),
        "surcout_temps_pct": round(
            100 * (fusion_retenue["Temps_epoque_s"] / fusion_simple["Temps_epoque_s"] - 1), 1
        ),
    }

    (reports_dir / "results_analysis.json").write_text(
        json.dumps(analysis, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Analyse ecrite : %s", reports_dir / "results_analysis.json")

    plots_dir = reports_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 4))
    plt.bar(results_df["Modele"], results_df["RMSE_test_mean"], yerr=results_df["RMSE_test_std"], color="#2d6a4f", capsize=4)
    plt.ylabel("RMSE test (bu/acre), moyenne +/- std sur 3 graines")
    plt.title("Comparaison des modeles (Tache 4)")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(plots_dir / "comparison_rmse.png", dpi=110)
    plt.close()


if __name__ == "__main__":
    run()
