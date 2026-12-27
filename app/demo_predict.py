"""Interface de demonstration (Streamlit) pour un utilisateur non technique (Tache 6, Partie B).

Un petit formulaire web : on remplit (ou on coche "inconnu" pour) chacune des 3 modalites, on
clique sur "Predire", et la page appelle l'API FastAPI (/predict puis /explain) et affiche le
resultat -- aucune ligne de commande ni code a ecrire pour l'utilisateur final.
"""

from __future__ import annotations

import os

import requests
import streamlit as st

# Adresse de l'API a appeler : modifiable via une variable d'environnement (utile en Docker,
# ou l'API et l'interface tournent dans des conteneurs differents avec des adresses differentes).
API_URL = os.environ.get("API_URL", "http://127.0.0.1:8099")

st.set_page_config(page_title="Demo - Prediction du rendement du mais (Iowa)", layout="centered")
st.title("Prediction du rendement du mais -- Iowa")
st.caption(f"Interface de demonstration appelant l'API ({API_URL}) -- Tache 6, Partie B.")

with st.sidebar:
    st.header("Etat du service")
    # Verifie que l'API repond avant meme que l'utilisateur essaie de predire quoi que ce soit.
    try:
        health = requests.get(f"{API_URL}/health", timeout=5).json()
        if health.get("status") == "ok":
            st.success(f"Modele charge : {health['model_name']} v{health['model_version']}")
        else:
            st.warning("Modele en cours de chargement...")
    except requests.RequestException as exc:
        st.error(f"API injoignable a {API_URL} : {exc}")

st.subheader("Modalites (toutes optionnelles -- cochez pour omettre)")

col1, col2 = st.columns(2)
with col1:
    use_county = st.checkbox("Comte connu", value=True)
    fips = st.text_input("Code FIPS (5 chiffres)", value="19131", disabled=not use_county)
    use_weather = st.checkbox("Meteo connue", value=True)
    avg_temp = st.slider("Temperature moyenne (degres C)", -20.0, 40.0, 11.4, disabled=not use_weather)
    rainfall = st.slider("Precipitations cumulees (mm)", 0.0, 2000.0, 730.0, disabled=not use_weather)

with col2:
    use_ndvi = st.checkbox("NDVI connu", value=True)
    ndvi_values = {}
    for month, label in zip(range(4, 11), ["Avril", "Mai", "Juin", "Juillet", "Aout", "Septembre", "Octobre"]):
        ndvi_values[month] = st.slider(f"NDVI {label}", 0.0, 1.0, 0.45, disabled=not use_ndvi, key=f"ndvi_{month}")

if st.button("Predire", type="primary"):
    # Ne met dans la requete que les modalites cochees "connues" -- une modalite decochee est
    # simplement omise, l'API saura la traiter comme manquante (voir Tache 5, Partie D.1).
    payload = {}
    if use_county:
        payload["fips"] = fips
    if use_weather:
        payload["avg_temp_nasa"] = avg_temp
        payload["rainfall_mm_nasa"] = rainfall
    if use_ndvi:
        for month, value in ndvi_values.items():
            payload[f"ndvi_{month:02d}"] = value

    try:
        pred_resp = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
        pred_resp.raise_for_status()
        pred = pred_resp.json()

        st.metric(
            "Rendement predit",
            f"{pred['prediction_bu_acre']} bu/acre",
            help=f"IC95% approx. +/- {pred['rmse_95ci_bu_acre']} bu/acre (incertitude globale du modele, Tache 5)",
        )
        st.write(f"Modalites utilisees : {', '.join(pred['modalities_used']) or 'aucune'}")
        if pred["missing_modalities"]:
            st.warning(f"Modalites absentes : {', '.join(pred['missing_modalities'])}")
        for note in pred["notes"]:
            st.info(note)
        st.caption(f"Latence : {pred['latency_ms']} ms -- modele {pred['model_name']} v{pred['model_version']}")

        explain_resp = requests.post(f"{API_URL}/explain", json=payload, timeout=10)
        if explain_resp.status_code == 200:
            explanation = explain_resp.json()
            st.subheader("Explication (contribution par modalite, Tache 5)")
            st.bar_chart(explanation["shapley_contributions"])
            for note in explanation["notes"]:
                st.caption(note)
    except requests.RequestException as exc:
        st.error(f"Erreur lors de l'appel a l'API : {exc}")
