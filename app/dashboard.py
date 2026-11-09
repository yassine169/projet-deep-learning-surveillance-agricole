"""Dashboard de suivi du pipeline (bonus DataOps) - LECTURE SEULE.

Affiche l'etat des etapes, les volumes, les taux de rejet, les resultats des
tests et la derive detectee. Ne permet AUCUNE saisie/ajout de donnees : ce
n'est pas un outil pour modifier le dataset, seulement pour l'observer.

Usage : .venv/Scripts/python -m streamlit run app/dashboard.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import load_params

st.set_page_config(page_title="Suivi pipeline - Projet 7", layout="wide")

STAGE_ORDER = [
    "ingest_yield", "ingest_weather", "ingest_ndvi",
    "validate_raw", "clean_yield", "align", "split",
]


@st.cache_data(ttl=10)
def load_reports(reports_dir: str) -> dict:
    reports = {}
    for stage in STAGE_ORDER:
        path = Path(reports_dir) / f"{stage}_stats.json"
        if path.exists():
            reports[stage] = json.loads(path.read_text(encoding="utf-8"))
    return reports


@st.cache_data(ttl=10)
def load_drift(reports_dir: str) -> dict | None:
    path = Path(reports_dir) / "drift_report.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def run_tests_readonly() -> tuple[bool, str]:
    """Relance pytest pour afficher le statut courant - LECTURE SEULE (ne
    modifie aucune donnee, ne fait qu'executer la suite de tests existante)."""
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"], capture_output=True, text=True, timeout=120
    )
    return result.returncode == 0, result.stdout[-3000:]


def main() -> None:
    params = load_params()
    reports_dir = params["paths"]["reports_dir"]

    st.title("Suivi du pipeline DataOps — Projet 7")
    st.caption(
        "Dashboard en lecture seule : affiche l'etat du pipeline deja execute. "
        "Pour relancer le pipeline, utiliser `make pipeline` (dvc repro)."
    )

    reports = load_reports(reports_dir)

    col1, col2, col3, col4 = st.columns(4)
    split_report = reports.get("split", {})
    col1.metric("Lignes train", split_report.get("n_train", "—"))
    col2.metric("Lignes val", split_report.get("n_val", "—"))
    col3.metric("Lignes test", split_report.get("n_test", "—"))
    col4.metric("NDVI", params["ndvi"]["source"], help="simulated = donnee simulee, pas reelle")

    st.subheader("Volumes et taux de rejet par etape")
    if reports:
        rows = []
        for stage, data in reports.items():
            rows.append(
                {
                    "etape": stage,
                    "entree": data.get("n_in"),
                    "sortie": data.get("n_out"),
                    "taux_rejet_%": round(data.get("rejection_rate", 0) * 100, 2),
                }
            )
        df_stages = pd.DataFrame(rows).set_index("etape").loc[[s for s in STAGE_ORDER if s in reports]]
        st.dataframe(df_stages, use_container_width=True)
    else:
        st.warning("Aucun rapport trouve - lance `make pipeline` d'abord.")

    st.subheader("Cohérence de l'alignement (country, year)")
    align = reports.get("align")
    if align:
        c1, c2 = st.columns(2)
        c1.metric("Cles communes aux 3 modalites", align.get("n_keys_common"))
        n_lost = len(align.get("keys_lost_from_weather", [])) + len(align.get("keys_lost_from_ndvi", []))
        c2.metric("Cles meteo/NDVI perdues sans trace", n_lost, delta_color="inverse")
        if n_lost == 0:
            st.success("Aucune perte de cle meteo/NDVI non comptee.")
        else:
            st.error(f"{n_lost} cle(s) meteo/NDVI perdue(s) - voir reports/align_stats.json")

    st.subheader("Tests de qualité")
    if st.button("Relancer les tests (pytest) et afficher le résultat"):
        with st.spinner("Exécution de pytest..."):
            ok, output = run_tests_readonly()
        (st.success if ok else st.error)("Tests OK" if ok else "Des tests ont échoué")
        st.code(output, language="text")
    else:
        st.info("Clique sur le bouton pour relancer la suite de tests (lecture seule, n'altère pas les données).")

    st.subheader("Détection de dérive")
    drift = load_drift(reports_dir)
    if drift:
        if drift.get("any_drift_detected"):
            st.warning(f"Dérive détectée entre `{drift['before']}` et `{drift['after']}`.")
        else:
            st.success("Aucune dérive détectée lors de la dernière comparaison.")
        with st.expander("Détail (numérique + catégoriel)"):
            st.json(drift)
    else:
        st.info("Aucun rapport de dérive trouvé - lance `make drift` pour en générer un.")

    st.subheader("Fiche de données")
    data_card_path = Path("docs/DATA_CARD.md")
    if data_card_path.exists():
        with st.expander("Voir docs/DATA_CARD.md"):
            st.markdown(data_card_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
