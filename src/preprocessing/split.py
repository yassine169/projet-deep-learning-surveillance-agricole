"""Decoupage du jeu de donnees fusionne en train/val/test, et calcul des statistiques
de normalisation (moyenne/ecart-type) utilisees plus tard pour entrainer les modeles.

Le decoupage se fait PAR COMTE (pas ligne par ligne au hasard) : c'est ce qui garantit
qu'un meme comte n'apparait jamais a la fois dans le train et dans le test, et evite
donc une fuite de donnees (voir tests/test_leakage.py).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.config import load_params
from src.common.logging_utils import get_logger
from src.common.stats_report import write_stage_report

STAGE = "split"


def numeric_feature_columns(params: dict) -> list[str]:
    """Liste des colonnes numeriques (meteo + NDVI mensuel) dont on va calculer les
    statistiques de normalisation."""
    months = params["ndvi"]["months"]
    return ["avg_temp_nasa", "rainfall_mm_nasa"] + [f"ndvi_{m:02d}" for m in months]


def split_by_entity(df: pd.DataFrame, params: dict, logger) -> dict[str, pd.DataFrame]:
    """Separe le jeu de donnees en train/val/test en repartissant les COMTES entre
    les 3 ensembles (pas les lignes individuellement) : toutes les lignes d'un comte
    donne vont entierement dans un seul ensemble, jamais partagees entre plusieurs.
    C'est la strategie anti-fuite de donnees recommandee par la Tache 3."""
    split_cfg = params["split"]
    entity_col = split_cfg["entity_column"]

    entities = sorted(df[entity_col].unique())
    # Graine fixee : le melange aleatoire des comtes est toujours le meme d'une
    # execution a l'autre (reproductibilite).
    rng = np.random.default_rng(params["seed"])
    shuffled = rng.permutation(entities)

    n = len(shuffled)
    n_train = int(round(n * split_cfg["train_fraction"]))
    n_val = int(round(n * split_cfg["val_fraction"]))

    # Le reste (apres train et val) part automatiquement dans le test.
    train_entities = set(shuffled[:n_train])
    val_entities = set(shuffled[n_train : n_train + n_val])
    test_entities = set(shuffled[n_train + n_val :])

    splits = {
        "train": df[df[entity_col].isin(train_entities)].copy(),
        "val": df[df[entity_col].isin(val_entities)].copy(),
        "test": df[df[entity_col].isin(test_entities)].copy(),
    }
    for name, split_df in splits.items():
        logger.info(
            "Split '%s' : %d lignes, %d entites (%s)",
            name, len(split_df), split_df[entity_col].nunique(), entity_col,
        )
    return splits


def split_by_year(df: pd.DataFrame, params: dict, logger) -> dict[str, pd.DataFrame]:
    """Strategie alternative : separe par annee plutot que par comte (ex. entrainer
    sur 2019-2020, tester sur 2021). Utile pour simuler un decalage temporel."""
    split_cfg = params["split"]
    train_years = set(split_cfg["train_years"])
    val_years = set(split_cfg["val_years"])
    test_years = set(split_cfg["test_years"])

    # Verifie qu'aucune annee n'est utilisee dans deux ensembles a la fois (ce
    # serait aussi une forme de fuite de donnees).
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


def split_dataset(df: pd.DataFrame, params: dict, logger) -> dict[str, pd.DataFrame]:
    """Choisit la strategie de split a utiliser selon configs/params.yaml (split.strategy)."""
    strategy = params["split"]["strategy"]
    if strategy == "by_entity":
        return split_by_entity(df, params, logger)
    if strategy == "by_year":
        return split_by_year(df, params, logger)
    raise ValueError(f"Strategie de split inconnue : {strategy}")


def compute_normalization_stats(train_df: pd.DataFrame, columns: list[str]) -> dict:
    """Calcule moyenne et ecart-type de chaque colonne numerique, UNIQUEMENT sur le
    train. Utiliser le val/test ici serait une fuite de donnees : le modele "verrait"
    indirectement des informations du test avant meme d'etre entraine."""
    stats = {}
    for col in columns:
        stats[col] = {"mean": float(train_df[col].mean()), "std": float(train_df[col].std(ddof=0))}
    return stats


def run(config_path: str = "configs/params.yaml") -> dict[str, pd.DataFrame]:
    """Point d'entree de l'etape : lit le jeu de donnees fusionne, le decoupe en
    train/val/test, calcule les statistiques de normalisation, sauvegarde les 3 CSV
    et les stats, et ecrit un rapport incluant la liste des comtes de chaque split
    (utile pour verifier manuellement l'absence de chevauchement)."""
    params = load_params(config_path)
    logger = get_logger(STAGE, params)

    df = pd.read_csv(Path(params["paths"]["merged_csv"]), dtype={"fips": str})
    n_in = len(df)

    splits = split_dataset(df, params, logger)

    feature_columns = numeric_feature_columns(params)
    norm_stats = compute_normalization_stats(splits["train"], feature_columns)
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
    entity_col = params["split"].get("entity_column", "fips")
    write_stage_report(
        params["paths"]["reports_dir"],
        STAGE,
        n_in=n_in,
        n_out=n_out,
        extra={
            "n_train": len(splits["train"]),
            "n_val": len(splits["val"]),
            "n_test": len(splits["test"]),
            "train_entities": sorted(splits["train"][entity_col].unique().tolist()),
            "val_entities": sorted(splits["val"][entity_col].unique().tolist()),
            "test_entities": sorted(splits["test"][entity_col].unique().tolist()),
        },
    )
    return splits


if __name__ == "__main__":
    run()
