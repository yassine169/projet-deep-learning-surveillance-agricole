"""Tache 5, Partie D.4 : decalage de distribution (ex. teste sur une periode/source
differente de celle vue a l'entrainement).

Notre split habituel (Tache 3) separe par COMTE pour eviter la fuite de donnees : train,
validation et test n'ont jamais de comte en commun. Ici, on fait l'inverse exprès pour ce
test de robustesse : on separe par ANNEE (entrainement sur 2019, validation sur 2020,
test sur 2021). Comme les memes comtes reviennent chaque annee, ca cree un decalage de
distribution "temporel" realiste (le modele voit une annee qu'il n'a jamais vue), tout en
gardant des comtes familiers -- la seule option raisonnable avec seulement 3 annees de
donnees disponibles.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import load_params
from src.common.logging_utils import get_logger
from src.data.dataset import NDVI_COLUMNS, WEATHER_COLUMNS, MultimodalDataset, build_county_vocab
from src.models.multimodal import load_model_config
from src.train import train_one_seed

STAGE = "robustness_distribution_shift"
TEMPORAL_DIR = Path("data/processed_temporal_shift")
SEEDS = [42, 123, 2024]


def build_temporal_split(merged_csv: str, train_year: int, val_year: int, test_year: int) -> dict[str, pd.DataFrame]:
    """Decalage de distribution temporel (Tache 5, Partie D.4) : entraine sur UNE annee,
    valide sur une autre, teste sur la 3e -- la seule option realiste avec 3 annees
    disponibles (2019-2021), documentee comme telle (pas un "autre pays/source")."""
    df = pd.read_csv(merged_csv, dtype={"fips": str})
    return {
        "train": df[df["year"] == train_year].copy(),
        "val": df[df["year"] == val_year].copy(),
        "test": df[df["year"] == test_year].copy(),
    }


def compute_normalization_stats(train_df: pd.DataFrame, columns: list[str], fallback_std: dict[str, float]) -> dict:
    """La meteo NASA POWER est un point unique par Etat et par annee (Tache 3) : au sein d'UNE
    seule annee d'entrainement, son ecart-type inter-comtes est quasi nul (bruit flottant,
    ~1e-15), pas une vraie variance nulle. Diviser par un tel ecart-type (meme protege par un
    epsilon fixe) fait exploser toute vraie difference meteo inter-annuelle au moment de
    normaliser val/test (annees differentes) -- d'ou un plancher base sur l'ecart-type inter-
    annees de la feature (calcule sur TOUTES les annees, pas seulement le train), qui reflete
    l'echelle physique reelle de la variable plutot qu'un epsilon numerique arbitraire."""
    stats = {}
    for c in columns:
        train_std = float(train_df[c].std(ddof=0))
        stats[c] = {"mean": float(train_df[c].mean()), "std": max(train_std, fallback_std[c])}
    return stats


def run(config_path: str = "configs/params.yaml") -> None:
    """Point d'entree de l'etape DVC `robustness_distribution_shift` : construit le split
    temporel 2019/2020/2021, reentraine `unimodal_weather` et `fusion_retenue` dessus (3
    graines), et compare leur RMSE a celui obtenu avec le split habituel par comte (Tache
    3/4) pour voir lequel generalise le mieux a une annee jamais vue."""
    params = load_params(config_path)
    logger = get_logger(STAGE, params)
    reports_dir = Path(params["paths"]["reports_dir"])
    TEMPORAL_DIR.mkdir(parents=True, exist_ok=True)

    splits = build_temporal_split(params["paths"]["merged_csv"], 2019, 2020, 2021)
    for name, split_df in splits.items():
        logger.info("[D.4] split temporel '%s' : %d lignes, %d comtes (annee fixe)",
                    name, len(split_df), split_df["fips"].nunique())

    feature_columns = WEATHER_COLUMNS + [c for c in NDVI_COLUMNS]
    full_df = pd.read_csv(params["paths"]["merged_csv"], dtype={"fips": str})
    fallback_std = {c: float(full_df[c].std(ddof=0)) for c in feature_columns}
    norm_stats = compute_normalization_stats(splits["train"], feature_columns, fallback_std)

    train_csv = TEMPORAL_DIR / "train.csv"
    val_csv = TEMPORAL_DIR / "val.csv"
    test_csv = TEMPORAL_DIR / "test.csv"
    norm_stats_path = TEMPORAL_DIR / "normalization_stats.json"
    splits["train"].to_csv(train_csv, index=False)
    splits["val"].to_csv(val_csv, index=False)
    splits["test"].to_csv(test_csv, index=False)
    norm_stats_path.write_text(json.dumps(norm_stats, indent=2), encoding="utf-8")

    county_vocab = build_county_vocab(splits["train"])
    counties_train = set(splits["train"]["fips"])
    counties_test = set(splits["test"]["fips"])
    county_overlap_ratio = len(counties_train & counties_test) / max(len(counties_test), 1)
    logger.info("[D.4] recouvrement comtes train(2019)/test(2021) = %.1f%% (contraste avec le split par entite, "
                "ou ce recouvrement est TOUJOURS 0%%)", county_overlap_ratio * 100)

    results = {}
    for variant in ["unimodal_weather", "fusion_retenue"]:
        model_cfg = load_model_config(f"configs/models/{variant}.yaml")
        train_ds = MultimodalDataset(train_csv, norm_stats_path, county_vocab, model_cfg["modalities"],
                                      county_unk_dropout_p=model_cfg.get("county_unk_dropout", 0.0))
        val_ds = MultimodalDataset(val_csv, norm_stats_path, county_vocab, model_cfg["modalities"])
        test_ds = MultimodalDataset(test_csv, norm_stats_path, county_vocab, model_cfg["modalities"])

        seed_results = []
        for seed in SEEDS:
            cfg = dict(model_cfg)
            cfg["epochs"] = 150
            cfg["patience"] = 20
            r = train_one_seed(seed, cfg, params["train"], train_ds, val_ds, test_ds, len(county_vocab), logger)
            seed_results.append({"seed": seed, "test_rmse": r["test"]["rmse"], "test_r2": r["test"]["r2"]})
            logger.info("[D.4][%s] seed=%d test_rmse=%.3f (split temporel 2019->2020->2021)",
                        variant, seed, r["test"]["rmse"])

        main_results_path = reports_dir / f"train_{variant}_seeds.json"
        main_rmse = json.loads(main_results_path.read_text(encoding="utf-8"))["test_rmse_mean"] if main_results_path.exists() else None

        results[variant] = {
            "seeds": seed_results,
            "test_rmse_mean": round(float(np.mean([s["test_rmse"] for s in seed_results])), 4),
            "test_rmse_std": round(float(np.std([s["test_rmse"] for s in seed_results])), 4),
            "test_rmse_mean_split_par_entite_tache4": round(main_rmse, 4) if main_rmse else None,
        }

    output = {
        "description": "Entrainement sur 2019, validation sur 2020, test sur 2021 (decalage temporel)",
        "n_train": len(splits["train"]), "n_val": len(splits["val"]), "n_test": len(splits["test"]),
        "county_overlap_ratio_train_test": round(county_overlap_ratio, 4),
        "results": results,
        "interpretation": (
            "Contrairement au split par entite (Tache 3/4), ou train/val/test n'ont JAMAIS de comte "
            "en commun, ce split temporel partage le plus souvent les memes comtes d'une annee a "
            "l'autre -- l'embedding de comte peut donc etre reellement appris ici (pas seulement le "
            "token 'inconnu'). Comparer test_rmse_mean ci-dessus a test_rmse_mean_split_par_entite_tache4 "
            "indique si le modele generalise mieux/moins bien a une annee non vue qu'a un comte non vu."
        ),
        "limite": (
            "Seulement 3 annees disponibles (2019-2021) -> train/val/test de 1 annee chacun (84-95 "
            "lignes), nettement plus petit et plus bruite qu'un vrai test de decalage de distribution "
            "(ex. un autre pays). A lire comme une demonstration de methode, pas un resultat definitif."
        ),
    }
    out_path = reports_dir / "robustness_distribution_shift.json"
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Rapport de decalage temporel ecrit : %s", out_path)


if __name__ == "__main__":
    run()
