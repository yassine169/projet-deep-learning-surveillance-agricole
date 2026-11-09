"""Decoupage train/val/test SANS fuite de donnees.

Un split aleatoire ligne a ligne serait dangereux ici : un meme (country, year,
crop) peut apparaitre jusqu'a 19 fois avec des valeurs tres proches (defaut
connu du Kaggle "Crop Yield Prediction", voir docs/DATA_CARD.md) - des lignes
quasi identiques se retrouveraient en train ET en test. On decoupe donc par
ANNEE (configs/params.yaml: split), jamais ligne a ligne.

La normalisation (moyenne/ecart-type) des variables continues est calculee
UNIQUEMENT sur le train, puis reappliquee telle quelle a val/test - jamais
l'inverse, sinon de l'information du futur (val/test) fuiterait dans
l'entrainement.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.config import load_params
from src.common.logging_utils import get_logger
from src.common.stats_report import write_stage_report

STAGE = "split"

NUMERIC_FEATURE_COLUMNS = [
    "rainfall_mm_kaggle",
    "pesticides_tonnes",
    "avg_temp_kaggle",
    "avg_temp_nasa",
    "rainfall_mm_nasa",
    "ndvi_mean",
]


def split_by_year(df: pd.DataFrame, params: dict, logger) -> dict[str, pd.DataFrame]:
    split_cfg = params["split"]
    assert split_cfg["strategy"] == "by_year", "seule la strategie 'by_year' est implementee"

    train_years = set(split_cfg["train_years"])
    val_years = set(split_cfg["val_years"])
    test_years = set(split_cfg["test_years"])

    overlap = (train_years & val_years) | (train_years & test_years) | (val_years & test_years)
    if overlap:
        raise ValueError(f"Chevauchement d'annees entre splits (fuite potentielle) : {overlap}")

    splits = {
        "train": df[df["year"].isin(train_years)].copy(),
        "val": df[df["year"].isin(val_years)].copy(),
        "test": df[df["year"].isin(test_years)].copy(),
    }
    for name, split_df in splits.items():
        logger.info("Split '%s' : %d lignes, annees=%s", name, len(split_df), sorted(split_df["year"].unique()))
    return splits


def compute_normalization_stats(train_df: pd.DataFrame, columns: list[str]) -> dict:
    """Moyenne/ecart-type calcules UNIQUEMENT sur le train."""
    stats = {}
    for col in columns:
        stats[col] = {"mean": float(train_df[col].mean()), "std": float(train_df[col].std(ddof=0))}
    return stats


def run(config_path: str = "configs/params.yaml") -> dict[str, pd.DataFrame]:
    params = load_params(config_path)
    logger = get_logger(__name__, params)

    df = pd.read_csv(Path(params["paths"]["merged_csv"]))
    n_in = len(df)

    splits = split_by_year(df, params, logger)

    norm_stats = compute_normalization_stats(splits["train"], NUMERIC_FEATURE_COLUMNS)
    logger.info("Normalisation calculee sur le train uniquement (%d lignes).", len(splits["train"]))

    processed_dir = Path(params["paths"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    splits["train"].to_csv(params["paths"]["train_csv"], index=False)
    splits["val"].to_csv(params["paths"]["val_csv"], index=False)
    splits["test"].to_csv(params["paths"]["test_csv"], index=False)

    stats_path = processed_dir / "normalization_stats.json"
    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(norm_stats, f, ensure_ascii=False, indent=2)

    n_out = sum(len(s) for s in splits.values())
    write_stage_report(
        params["paths"]["reports_dir"],
        STAGE,
        n_in=n_in,
        n_out=n_out,
        extra={
            "n_train": len(splits["train"]),
            "n_val": len(splits["val"]),
            "n_test": len(splits["test"]),
            "train_years": sorted(splits["train"]["year"].unique().tolist()),
            "val_years": sorted(splits["val"]["year"].unique().tolist()),
            "test_years": sorted(splits["test"]["year"].unique().tolist()),
        },
    )
    return splits


if __name__ == "__main__":
    run()
