"""Tests de l'API de prediction (Tache 6, Partie B) : on simule un vrai client HTTP
(TestClient de FastAPI) qui appelle les points d'acces /health, /model-info, /predict,
/explain et /metrics, exactement comme le ferait l'interface Streamlit ou un utilisateur reel.
"""

from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.serving.api import app


@pytest.fixture(scope="module")
def client(served_model):
    # `served_model` (tests/conftest.py) "skip" proprement si aucun modele "production" n'est
    # enregistre dans le registre MLflow (environnement frais, CI) -- evite de dupliquer la
    # meme verification ici avant de demarrer le cycle de vie de l'app (qui ferait la meme
    # chose, mais en echouant au lieu de "skip").
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def sample_row() -> dict:
    """Une vraie ligne du jeu de test, utilisee comme exemple realiste pour les requetes."""
    df = pd.read_csv("data/processed/test.csv", dtype={"fips": str})
    return df.iloc[0].to_dict()


def test_health(client):
    """/health doit confirmer que le service tourne et qu'un modele est bien charge."""
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_model_info(client):
    """/model-info doit renvoyer l'identite du modele charge et ses metriques de reference."""
    resp = client.get("/model-info")
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_name"] == "fusion_retenue_optimized"
    assert "county" in body["modalities"]
    assert body["reference_metrics"]["test_rmse"] > 0


def test_metrics_prometheus_format(client):
    """/metrics expose des statistiques techniques (nombre de requetes, etc.) dans le format
    texte attendu par un outil de supervision comme Prometheus."""
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "api_requests_total" in resp.text or resp.text == ""


def test_predict_nominal(client, sample_row):
    """Cas normal : les 3 modalites sont presentes -> la prediction doit utiliser les 3."""
    payload = {
        "fips": sample_row["fips"],
        "avg_temp_nasa": sample_row["avg_temp_nasa"],
        "rainfall_mm_nasa": sample_row["rainfall_mm_nasa"],
        **{f"ndvi_{m:02d}": sample_row[f"ndvi_{m:02d}"] for m in (4, 5, 6, 7, 8, 9, 10)},
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert isinstance(body["prediction_bu_acre"], float)
    assert set(body["modalities_used"]) == {"county", "weather", "ndvi"}
    assert body["missing_modalities"] == []
    assert body["rmse_95ci_bu_acre"] > 0  # incertitude honnete (IC 95% bootstrap, Tache 5)
    assert body["latency_ms"] > 0


def test_predict_missing_modality(client, sample_row):
    """Si on omet completement le NDVI dans la requete, l'API doit quand meme repondre, et
    signaler clairement "ndvi" comme modalite manquante (pas utilisee pour cette prediction)."""
    payload = {
        "fips": sample_row["fips"],
        "avg_temp_nasa": sample_row["avg_temp_nasa"],
        "rainfall_mm_nasa": sample_row["rainfall_mm_nasa"],
        # ndvi omis entierement
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert "ndvi" in body["missing_modalities"]
    assert "ndvi" not in body["modalities_used"]


def test_predict_missing_county_has_note(client, sample_row):
    """Particularite de notre architecture FiLM : masquer le comte ne change rien a la
    prediction (le comte sert seulement a moduler les autres modalites, pas a predire
    directement) -- l'API doit le signaler EXPLICITEMENT dans une note, pas cacher cette
    limite."""
    payload = {
        "avg_temp_nasa": sample_row["avg_temp_nasa"],
        "rainfall_mm_nasa": sample_row["rainfall_mm_nasa"],
        **{f"ndvi_{m:02d}": sample_row[f"ndvi_{m:02d}"] for m in (4, 5, 6, 7, 8, 9, 10)},
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert "county" in body["missing_modalities"]
    assert "county" not in body["modalities_used"]
    assert any("FiLM" in note for note in body["notes"])


def test_predict_invalid_fips(client):
    """Entree invalide : un code FIPS qui n'est pas un nombre -> Pydantic doit rejeter la
    requete AVANT qu'elle n'atteigne le modele (code HTTP 422 = "entite non traitable")."""
    resp = client.post("/predict", json={"fips": "abc"})
    assert resp.status_code == 422


def test_predict_invalid_temperature_out_of_range(client):
    """Entree invalide : une temperature hors plage plausible doit aussi etre rejetee."""
    resp = client.post("/predict", json={"avg_temp_nasa": 999.0})
    assert resp.status_code == 422


def test_predict_invalid_type(client):
    """Entree invalide : un texte la ou un nombre est attendu doit etre rejete."""
    resp = client.post("/predict", json={"avg_temp_nasa": "pas-un-nombre"})
    assert resp.status_code == 422


def test_explain_bonus(client, sample_row):
    """/explain (bonus) doit renvoyer la contribution de chaque modalite (valeurs de Shapley,
    Tache 5) -- avec la meme particularite que ci-dessus : la contribution du comte est
    toujours 0 (son role est de moduler, pas de contribuer directement)."""
    payload = {
        "fips": sample_row["fips"],
        "avg_temp_nasa": sample_row["avg_temp_nasa"],
        "rainfall_mm_nasa": sample_row["rainfall_mm_nasa"],
        **{f"ndvi_{m:02d}": sample_row[f"ndvi_{m:02d}"] for m in (4, 5, 6, 7, 8, 9, 10)},
    }
    resp = client.post("/explain", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert set(body["shapley_contributions"].keys()) == {"county", "weather", "ndvi"}
    assert body["shapley_contributions"]["county"] == 0.0
    assert any("FiLM" in note for note in body["notes"])
