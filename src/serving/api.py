"""API web (FastAPI) qui sert le modele de prediction du rendement en production (Tache 6).

C'est le "serveur" que l'utilisateur (ou l'interface Streamlit) appelle par HTTP pour obtenir
une prediction. Au demarrage, elle charge UNE SEULE FOIS le modele depuis le registre MLflow
(alias "production") et le garde en memoire -- ensuite chaque requete /predict est rapide car
elle n'a plus qu'a faire une passe avant (forward) sur un modele deja charge.
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import torch
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from src.explainability import shapley_values_per_example
from src.serving.model_loader import ServedModel, load_production_model
from src.serving.preprocessing import preprocess_request
from src.serving.reference_metrics import compute_reference_metrics
from src.serving.schemas import (
    ExplainResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
)

# Compteurs/histogrammes Prometheus : des compteurs que l'endpoint /metrics expose, pour qu'un
# outil de supervision (Prometheus/Grafana) puisse suivre le trafic et la sante de l'API dans le
# temps (Tache 6, Partie D.1).
REQUEST_COUNT = Counter("api_requests_total", "Nombre de requetes recues", ["endpoint", "status"])
REQUEST_LATENCY = Histogram("api_request_latency_seconds", "Latence des requetes", ["endpoint"])
MISSING_MODALITY_COUNT = Counter("api_missing_modality_total", "Nombre de modalites manquantes par requete", ["modality"])

MODEL_CARD_URL = "/static/MODEL_CARD.md"

logger = logging.getLogger(__name__)

# Petit "sac" partage entre les requetes : contient le modele charge et ses metriques de
# reference, remplis une fois au demarrage par `lifespan` ci-dessous.
state: dict[str, object] = {"served": None, "reference_metrics": None, "startup_error": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Code execute UNE FOIS au demarrage du serveur (avant la premiere requete) et une fois a
    l'arret -- c'est ici qu'on charge le modele en memoire, pour ne pas le recharger a chaque
    appel de /predict (ce qui serait beaucoup trop lent).

    Le registre MLflow peut ne contenir aucun modele "production" (ex. registre vide en CI) :
    dans ce cas, le serveur demarre quand meme en mode degrade plutot que de planter tout le
    processus -- /health signale l'erreur, /predict et /explain repondent 503 (voir _served()).
    """
    try:
        served = load_production_model()
        state["served"] = served
        state["reference_metrics"] = compute_reference_metrics(served)
    except Exception as exc:
        logger.error("Impossible de charger le modele de production au demarrage : %s", exc)
        state["startup_error"] = str(exc)
    yield  # l'API tourne normalement ici, entre le demarrage et l'arret
    state.clear()


app = FastAPI(title="Surveillance agricole -- API de prediction du rendement", version="1.0", lifespan=lifespan)


def _served() -> ServedModel:
    """Recupere le modele charge en memoire, ou renvoie une erreur HTTP 503 (service
    indisponible) si le serveur est encore en train de demarrer."""
    served = state.get("served")
    if served is None:
        raise HTTPException(status_code=503, detail="Modele non charge")
    return served  # type: ignore[return-value]


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Point d'acces simple pour verifier que le service tourne et que le modele est charge
    (utilise par Docker/CI pour savoir si le conteneur est pret, et par le monitoring). Repond
    toujours (meme si le modele n'a pas pu etre charge au demarrage), pour que le conteneur
    reste diagnosticable plutot que de simplement ne jamais repondre."""
    served = state.get("served")
    if served is None:
        if state.get("startup_error"):
            return HealthResponse(status="error", model_loaded=False)
        return HealthResponse(status="loading", model_loaded=False)
    return HealthResponse(
        status="ok", model_loaded=True, model_name=served.model_name, model_version=served.model_version
    )


@app.get("/model-info", response_model=ModelInfoResponse)
def model_info() -> ModelInfoResponse:
    """Renvoie les informations sur le modele actuellement servi : sa version, la date
    d'entrainement, ses metriques de reference et un lien vers sa fiche (model card)."""
    served = _served()
    reference_metrics = state["reference_metrics"]
    created_at = datetime.fromtimestamp(served.creation_timestamp_ms / 1000, tz=timezone.utc).isoformat()
    return ModelInfoResponse(
        model_name=served.model_name,
        model_version=served.model_version,
        run_id=served.run_id,
        git_commit=served.git_commit,
        created_at=created_at,
        modalities=served.model_cfg["modalities"],
        reference_metrics=reference_metrics,  # type: ignore[arg-type]
        model_card_url=MODEL_CARD_URL,
    )


@app.get("/metrics")
def metrics() -> Response:
    """Expose les compteurs Prometheus ci-dessus dans le format texte que Prometheus sait lire
    (scraping) -- pas destine a etre lu par un humain directement."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    """Le point d'acces principal : recoit les 3 modalites (comte/meteo/NDVI, chacune optionnelle)
    et renvoie la prediction de rendement (en bu/acre), avec une estimation d'incertitude et la
    liste des modalites reellement utilisees."""
    t0 = time.perf_counter()  # pour mesurer la latence de la requete
    served = _served()
    try:
        # Transforme la requete (donnees brutes) en tenseurs PyTorch normalises, exactement
        # comme a l'entrainement (voir src/serving/preprocessing.py).
        inputs, mask, modalities_used, missing_modalities = preprocess_request(
            served, request.fips, request.avg_temp_nasa, request.rainfall_mm_nasa, request.ndvi_by_month()
        )
    except Exception as exc:
        REQUEST_COUNT.labels(endpoint="/predict", status="error").inc()
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    for modality in missing_modalities:
        MISSING_MODALITY_COUNT.labels(modality=modality).inc()

    # `torch.no_grad()` : on desactive le calcul des gradients (inutile a l'inference, on ne
    # fait pas d'entrainement ici) -- plus rapide et moins de memoire utilisee.
    with torch.no_grad():
        prediction = served.model(inputs, mask).item()

    notes = []
    if "county" in missing_modalities:
        notes.append(
            "Le comte est absent de la requete : par construction de l'architecture (FiLM "
            "conditionne par le comte, jamais masque), cela n'a aucun effet sur la prediction "
            "(voir Tache 5, Partie D.1/E.1)."
        )
    if request.fips is not None and request.fips not in served.county_vocab:
        notes.append(f"Comte '{request.fips}' inconnu du modele (jamais vu a l'entrainement) : traite comme 'inconnu'.")

    latency_ms = (time.perf_counter() - t0) * 1000
    REQUEST_COUNT.labels(endpoint="/predict", status="ok").inc()
    REQUEST_LATENCY.labels(endpoint="/predict").observe(latency_ms / 1000)

    reference_metrics = state["reference_metrics"]
    return PredictResponse(
        prediction_bu_acre=round(prediction, 2),
        rmse_95ci_bu_acre=reference_metrics["test_rmse_ci95_halfwidth"],  # type: ignore[index]
        model_name=served.model_name,
        model_version=served.model_version,
        modalities_used=modalities_used,
        missing_modalities=missing_modalities,
        notes=notes,
        latency_ms=round(latency_ms, 3),
    )


@app.post("/explain", response_model=ExplainResponse)
def explain(request: PredictRequest) -> ExplainResponse:
    """Bonus (Tache 6, Partie B) : contribution de chaque modalite pour CETTE prediction,
    reutilise directement les fonctions de Shapley par exemple de la Tache 5 (Partie E.1)."""
    served = _served()
    try:
        inputs, mask, _, missing_modalities = preprocess_request(
            served, request.fips, request.avg_temp_nasa, request.rainfall_mm_nasa, request.ndvi_by_month()
        )
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    modalities = served.model_cfg["modalities"]
    batch = {"inputs": inputs, "mask": mask}
    # Calcule combien chaque modalite (comte/meteo/NDVI) a contribue a CETTE prediction precise,
    # en comparant la prediction avec toutes les combinaisons de modalites masquees (Tache 5).
    result = shapley_values_per_example(served.model, batch, modalities, 0)

    notes = []
    if "county" in modalities:
        notes.append(
            "La contribution Shapley du comte est structurellement nulle : le comte conditionne "
            "FiLM et n'est jamais masque dans la fonction caracteristique (propriete "
            "architecturale documentee en Tache 5, pas une absence d'effet reel)."
        )
    for modality in missing_modalities:
        notes.append(f"Modalite '{modality}' absente de la requete : traitee comme manquante (masque a 0).")

    return ExplainResponse(
        prediction_bu_acre=round(result["full_prediction"], 2),
        baseline_prediction_bu_acre=round(result["baseline_prediction"], 2),
        shapley_contributions=result["shapley_contributions"],
        interaction_residual=result["emap_style_interaction_residual"],
        interpretation=result["interpretation_interaction"],
        notes=notes,
    )
