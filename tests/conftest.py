"""Fixtures pytest partagees par tous les fichiers de test.

Une "fixture" pytest est une fonction preparee a l'avance (ex. charger un fichier CSV) que
pytest injecte automatiquement dans un test des que celui-ci demande un parametre portant le
meme nom. Ca evite de recopier le meme code de chargement de donnees dans chaque test.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

# Permet d'importer "src.xxx" meme si pytest est lance depuis un autre dossier que la racine.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import load_params

# Le code FIPS (identifiant de comte) doit toujours etre lu comme du texte ("19153"), jamais
# comme un nombre, sinon un zero au debut ("08013") serait perdu silencieusement par pandas.
FIPS_DTYPE = {"fips": str}


@pytest.fixture(scope="session")
def params():
    """Charge une seule fois (scope="session") la configuration configs/params.yaml,
    pour que tous les tests de la session utilisent exactement les memes parametres."""
    return load_params("configs/params.yaml")


@pytest.fixture(scope="session")
def df_yield_raw(params):
    """Donnees de rendement brutes (avant nettoyage), telles que recuperees de l'API USDA NASS."""
    return pd.read_csv(params["paths"]["yield_csv"], dtype=FIPS_DTYPE)


@pytest.fixture(scope="session")
def df_weather(params):
    """Donnees meteo brutes (temperature et pluie) venant de l'API NASA POWER."""
    return pd.read_csv(params["paths"]["weather_csv"])


@pytest.fixture(scope="session")
def df_ndvi(params):
    """Donnees NDVI brutes (indice de vegetation satellite), par comte et par mois."""
    return pd.read_csv(params["paths"]["ndvi_csv"], dtype=FIPS_DTYPE)


@pytest.fixture(scope="session")
def df_yield_clean(params):
    """Rendement apres l'etape de nettoyage (doublons et comtes fictifs retires)."""
    return pd.read_csv(Path(params["paths"]["interim_dir"]) / "yield_clean.csv", dtype=FIPS_DTYPE)


@pytest.fixture(scope="session")
def df_merged(params):
    """Les 3 modalites (rendement, meteo, NDVI) deja fusionnees en une seule table."""
    return pd.read_csv(Path(params["paths"]["merged_csv"]), dtype=FIPS_DTYPE)


@pytest.fixture(scope="session")
def df_train(params):
    """Le morceau "entrainement" du jeu de donnees, apres le decoupage par comte."""
    return pd.read_csv(params["paths"]["train_csv"], dtype=FIPS_DTYPE)


@pytest.fixture(scope="session")
def df_val(params):
    """Le morceau "validation" (sert a regler le modele, jamais a l'evaluation finale)."""
    return pd.read_csv(params["paths"]["val_csv"], dtype=FIPS_DTYPE)


@pytest.fixture(scope="session")
def df_test(params):
    """Le morceau "test" (reserve a la toute derniere evaluation, jamais vu pendant l'entrainement)."""
    return pd.read_csv(params["paths"]["test_csv"], dtype=FIPS_DTYPE)


@pytest.fixture(scope="session")
def served_model():
    """Les tests de la Tache 6 (serving/API) sont des tests d'INTEGRATION : ils exigent
    qu'un modele ait deja ete enregistre dans le registre MLflow avec l'alias "production"
    (via `make model-select`, Tache 5 Partie F) -- une etape separee de `dvc repro` (le CI
    "smoke test" ne la lance pas). Sur un environnement frais (CI, clone neuf), aucun modele
    n'est encore enregistre : on "skip" proprement plutot que d'echouer, avec une raison
    explicite, au lieu de pretendre que l'API est testee alors qu'elle ne peut pas l'etre."""
    from src.serving.model_loader import load_production_model

    try:
        return load_production_model()
    except Exception as exc:
        # pytest.skip() marque le test comme "ignore" (pas "echoue") : c'est normal sur une
        # machine neuve qui n'a jamais encore entraine/enregistre de modele.
        pytest.skip(
            f"Aucun modele 'production' dans le registre MLflow (attendu sur un environnement "
            f"frais sans `make model-select` prealable) : {exc}"
        )
