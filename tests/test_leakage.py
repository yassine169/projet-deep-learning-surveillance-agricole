"""Tests ANTI-FUITE DE DONNEES (Tache 3, A.2 point 5, 4e categorie demandee).

"Fuite de donnees" (data leakage) = quand le modele "voit" indirectement, pendant
l'entrainement, une information qu'il ne devrait voir qu'au moment du test. Si ca arrive, les
performances mesurees sont fausses (trop optimistes) : le modele a un peu "triche".

Dans notre projet, le risque principal est qu'un MEME comte se retrouve a la fois dans le jeu
d'entrainement et dans le jeu de test : le modele pourrait alors "memoriser" ce comte precis au
lieu d'apprendre une regle generale. C'est pour ca qu'on decoupe TOUJOURS par comte entier
(jamais ligne par ligne au hasard) -- voir src/preprocessing/split.py, fonction split_by_entity.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.preprocessing.split import compute_normalization_stats, split_by_year


def test_no_fips_overlap_between_splits(df_train, df_val, df_test):
    """Le test le plus important du projet : verifie qu'aucun code FIPS (comte) n'apparait a
    la fois dans train et val, train et test, ou val et test."""
    fips_train = set(df_train["fips"].unique())
    fips_val = set(df_val["fips"].unique())
    fips_test = set(df_test["fips"].unique())

    # "&" entre deux ensembles donne leur intersection : si elle n'est pas vide, il y a fuite.
    assert not (fips_train & fips_val), f"Comtes communs train/val : {fips_train & fips_val}"
    assert not (fips_train & fips_test), f"Comtes communs train/test : {fips_train & fips_test}"
    assert not (fips_val & fips_test), f"Comtes communs val/test : {fips_val & fips_test}"


def test_split_by_year_raises_on_overlapping_config():
    """Si quelqu'un configure un decoupage "par annee" avec une annee presente a la fois dans
    train et dans val (erreur de configuration), le code doit refuser de continuer (lever une
    ValueError) plutot que de produire silencieusement un decoupage fuite."""
    df = pd.DataFrame({"year": [2019, 2020, 2021], "fips": ["19900"] * 3})
    bad_params = {
        "split": {
            "strategy": "by_year",
            "train_years": [2019, 2020],
            "val_years": [2020],  # 2020 est aussi dans train_years : chevauchement volontaire
            "test_years": [2021],
        }
    }
    import logging

    try:
        split_by_year(df, bad_params, logging.getLogger("test"))
        assert False, "Un chevauchement d'annees entre splits aurait du lever une erreur."
    except ValueError as exc:
        assert "2020" in str(exc)  # le message d'erreur doit bien designer l'annee en conflit


def test_normalization_stats_file_exists_and_is_train_only(params, df_train):
    """La "normalisation" (mise a l'echelle des variables, ex. soustraire la moyenne) doit
    etre calculee UNIQUEMENT sur le train. Si on incluait val/test dans ce calcul, le modele
    "verrait" indirectement des statistiques du test avant meme d'etre entraine -- une autre
    forme de fuite, plus subtile que le partage de comtes."""
    stats_path = Path(params["paths"]["processed_dir"]) / "normalization_stats.json"
    assert stats_path.exists(), "normalization_stats.json devrait etre genere par src.preprocessing.split"

    saved_stats = json.loads(stats_path.read_text(encoding="utf-8"))
    # On recalcule nous-memes la moyenne a partir du train, et on verifie qu'elle correspond
    # bien a celle sauvegardee par le pipeline (sinon : autre chose que le train a ete utilise).
    recomputed_from_train = compute_normalization_stats(df_train, list(saved_stats.keys()))

    for col, stats in saved_stats.items():
        assert abs(stats["mean"] - recomputed_from_train[col]["mean"]) < 1e-9, (
            f"La moyenne sauvegardee pour '{col}' ne correspond pas a une moyenne calculee sur le train seul "
            "-> risque de fuite si val/test ont ete inclus dans le calcul."
        )


def test_same_fips_not_split_across_sets(df_train, df_val, df_test):
    """Deuxieme verification (complementaire au premier test), redondante volontairement :
    mieux vaut deux tests qui disent la meme chose qu'un seul test et un bug de fuite qui passe
    inapercu."""
    keys_train = set(df_train["fips"].unique())
    keys_val = set(df_val["fips"].unique())
    keys_test = set(df_test["fips"].unique())

    assert not (keys_train & keys_val), "Des comtes sont partages entre train et val."
    assert not (keys_train & keys_test), "Des comtes sont partages entre train et test."
    assert not (keys_val & keys_test), "Des comtes sont partages entre val et test."
