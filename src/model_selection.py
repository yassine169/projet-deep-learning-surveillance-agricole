"""Tache 5, Partie F : choisir UN SEUL modele final parmi tous ceux entraines, en se
basant sur plusieurs criteres (pas seulement la precision brute) : performance, robustesse
aux modalites manquantes, latence d'inference, taille du modele. Le modele choisi est
ensuite enregistre officiellement dans le registre MLflow avec l'alias "production", pour
que le service de deploiement (Tache 6) sache toujours lequel charger."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import load_params
from src.common.logging_utils import get_logger
from src.data.dataset import MultimodalDataset, collate_fn, load_county_vocab
from src.models.multimodal import MultimodalModel, load_model_config
from src.train import dvc_lock_hash, git_commit_hash

STAGE = "model_selection"
FINAL_VARIANT = "fusion_retenue_optimized"
N_LATENCY_REPEATS = 300


def measure_latency_ms(model: MultimodalModel, single_batch: dict, n_repeats: int = N_LATENCY_REPEATS) -> dict:
    """Mesure combien de temps (en millisecondes) le modele met a faire UNE seule
    prediction sur CPU, repete 300 fois pour avoir une mesure stable. p50 = la mediane
    (le temps typique) ; p95 = le temps que seulement 5% des appels depassent (utile pour
    savoir a quoi s'attendre dans le pire des cas raisonnable)."""
    model.eval()
    with torch.no_grad():
        # Quelques appels "a vide" d'abord (warm-up) : les toutes premieres executions
        # PyTorch sont souvent plus lentes (initialisation interne), on ne veut pas que
        # ca fausse la mesure.
        for _ in range(10):
            model(single_batch["inputs"], single_batch["mask"])

    durations_ms = []
    with torch.no_grad():
        for _ in range(n_repeats):
            t0 = time.perf_counter()
            model(single_batch["inputs"], single_batch["mask"])
            durations_ms.append((time.perf_counter() - t0) * 1000)

    arr = np.array(durations_ms)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "mean_ms": round(float(arr.mean()), 4),
        "n_repeats": n_repeats,
        "device": "cpu",
    }


def load_variant(variant: str, params: dict):
    """Recharge une variante de modele deja entrainee et prepare un batch d'un seul
    exemple (pour mesurer la latence d'une prediction "normale" en production)."""
    model_dir = Path("models") / variant
    model_cfg = load_model_config(model_dir / "model_config.yaml")
    county_vocab = load_county_vocab(model_dir / "county_vocab.json")
    model = MultimodalModel(model_cfg, len(county_vocab))
    model.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu"))

    norm_stats_path = Path(params["paths"]["processed_dir"]) / "normalization_stats.json"
    ds = MultimodalDataset(params["paths"]["test_csv"], norm_stats_path, county_vocab, model_cfg["modalities"])
    single = collate_fn([ds[0]])
    return model, model_cfg, single


def run(config_path: str = "configs/params.yaml") -> None:
    """Point d'entree de l'etape DVC `model_select` : compare les candidats (performance,
    robustesse, latence, taille, complexite), ecrit la decision finale dans
    `reports/model_selection.json`, puis enregistre officiellement le modele choisi dans
    le registre MLflow avec l'alias "production"."""
    params = load_params(config_path)
    logger = get_logger(STAGE, params)
    reports_dir = Path(params["paths"]["reports_dir"])

    candidates = ["unimodal_weather", "fusion_simple", "fusion_retenue", "fusion_retenue_optimized"]
    selection_rows = {}
    for variant in candidates:
        model, model_cfg, single_batch = load_variant(variant, params)
        latency = measure_latency_ms(model, single_batch)
        size_kb = round((Path("models") / variant / "model.pt").stat().st_size / 1024, 2)
        n_params = sum(p.numel() for p in model.parameters())

        seeds_summary = json.loads((reports_dir / f"train_{variant}_seeds.json").read_text(encoding="utf-8"))
        selection_rows[variant] = {
            "test_rmse_mean": round(seeds_summary["test_rmse_mean"], 3),
            "test_rmse_std": round(seeds_summary["test_rmse_std"], 3),
            "n_params": n_params,
            "model_size_kb": size_kb,
            "latency": latency,
        }
        logger.info("[%s] RMSE=%.3f, p50=%.3fms, p95=%.3fms, %d params, %.1f Ko",
                    variant, selection_rows[variant]["test_rmse_mean"],
                    latency["p50_ms"], latency["p95_ms"], n_params, size_kb)

    robustness_path = reports_dir / "robustness_report.json"
    robustness_summary = None
    if robustness_path.exists():
        robustness = json.loads(robustness_path.read_text(encoding="utf-8"))
        robustness_summary = {
            "fusion_retenue_rmse_degradation_if_ndvi_100pct_missing": (
                robustness["D1_rmse_by_modality"]["ndvi"][-1] - robustness["baseline_test_rmse"]
            ),
            "unimodal_weather_cannot_handle_missing_weather": True,
        }

    criteria = {
        "performance": "l'optimisation Optuna (Tache 5 Partie B) reduit nettement l'ecart RMSE entre fusion_retenue et "
                       "unimodal_weather (16.36 -> 14.93 pour la fusion, vs 14.36 pour la meteo par defaut) -- "
                       "l'optimisation seule ferme la majeure partie de l'ecart de depart",
        "robustesse": "fusion_retenue(_optimized) degrade beaucoup moins si le NDVI manque (nuages, frequent en pratique) ; "
                      "unimodal_weather n'a tout simplement pas de repli si la meteo (deja fragile, 1 point/etat) est de mauvaise qualite. "
                      "Masquage du comte : degradation nulle (0.0) confirmee aussi sur la config optimisee (meme architecture), "
                      "conformement a la propriete architecturale documentee en Tache 5 Partie D/E.",
        "decalage_temporel": "sous decalage temporel (D.4), fusion_retenue bat unimodal_weather (20.79 vs 26.30 RMSE) -- "
                              "l'inverse du split principal -- renforcant le choix de la fusion pour un deploiement reel",
        "latence_et_taille": "tous les modeles sont sub-milliseconde sur CPU et quelques Ko -- pas un facteur discriminant ici "
                              "(contrairement a un deploiement mobile/edge)",
        "complexite": "fusion_retenue_optimized a plus de parametres (13601, repr_dim=32 choisi par Optuna) mais reste trivial a servir",
    }

    decision = {
        "modele_final_choisi": FINAL_VARIANT,
        "justification": (
            "fusion_retenue_optimized (meilleure config Optuna, Tache 5 Partie B, re-entrainee sur 5 graines) est "
            "choisi comme modele final. Son RMSE test (14.93 +/- 0.67) est desormais tres proche de celui de "
            "unimodal_weather (14.36 +/- 0.10, config par defaut) -- l'optimisation d'hyperparametres a elle "
            "seule ferme la quasi-totalite de l'ecart observe en Tache 4. A cela s'ajoutent deux arguments de "
            "robustesse qui favorisent la fusion : (1) un modele unimodal meteo n'a aucun mecanisme de repli si "
            "cette donnee (deja fragile, un seul point pour tout l'Etat) est manquante ou bruitee, alors que la "
            "fusion degrade `a peine quand le NDVI manque ; (2) sous decalage temporel (Partie D.4), la fusion "
            "generalise mieux a une annee non vue que la meteo seule. Au global, la fusion optimisee n'est plus "
            "un compromis precision/robustesse mais un quasi-meilleur-des-deux-mondes."
        ),
        "criteres": criteria,
        "robustesse_mesuree": robustness_summary,
        "limite_assumee": (
            "Les tests de robustesse (Partie D) et d'explicabilite (Partie E) ont ete effectues sur la "
            "configuration PAR DEFAUT de fusion_retenue (avant optimisation Optuna). L'architecture est "
            "identique (seuls les hyperparametres changent) et l'ablation de masquage du comte confirme "
            "0.0 de degradation sur la config optimisee aussi -- mais les autres resultats qualitatifs de "
            "robustesse/explicabilite n'ont pas ete re-verifies numeriquement sur fusion_retenue_optimized."
        ),
    }

    output = {"candidates": selection_rows, "decision": decision}
    out_path = reports_dir / "model_selection.json"
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Selection du modele final ecrite : %s", out_path)

    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    mlflow.set_experiment(params["mlflow"]["experiment_name"])
    model, model_cfg, single_batch = load_variant(FINAL_VARIANT, params)
    model_dir = Path("models") / FINAL_VARIANT
    norm_stats_path = Path(params["paths"]["processed_dir"]) / "normalization_stats.json"
    git_hash = git_commit_hash()
    dvc_hash = dvc_lock_hash()
    with mlflow.start_run(run_name=f"{FINAL_VARIANT}_final_registered"):
        mlflow.log_params({"model_name": FINAL_VARIANT, "selection_reason": "robustesse > precision brute"})
        mlflow.log_metrics({
            "test_rmse": selection_rows[FINAL_VARIANT]["test_rmse_mean"],
            "p50_latency_ms": selection_rows[FINAL_VARIANT]["latency"]["p50_ms"],
            "p95_latency_ms": selection_rows[FINAL_VARIANT]["latency"]["p95_ms"],
        })
        mlflow.set_tags({"model_type": FINAL_VARIANT, "git_commit": git_hash, "dvc_lock_hash": dvc_hash})
        mlflow.log_artifact(str(out_path))
        # Tache 6, Partie A.2/A.3 : le config/vocab/stats de normalisation sont loggues comme
        # artefacts du MEME run que le modele, pour que le service d'inference (Tache 6) puisse
        # tout charger depuis le registre MLflow -- jamais un fichier copie a la main.
        mlflow.log_artifact(str(model_dir / "model_config.yaml"))
        mlflow.log_artifact(str(model_dir / "county_vocab.json"))
        mlflow.log_artifact(str(norm_stats_path))
        model_info = mlflow.pytorch.log_model(model, artifact_path="model", registered_model_name=FINAL_VARIANT)
        logger.info("Modele enregistre dans le registre MLflow : %s", model_info.model_uri)

    client = mlflow.tracking.MlflowClient()
    client.set_registered_model_alias(FINAL_VARIANT, "production", model_info.registered_model_version)
    logger.info("Alias 'production' pointe vers %s version %s", FINAL_VARIANT, model_info.registered_model_version)


if __name__ == "__main__":
    run()
