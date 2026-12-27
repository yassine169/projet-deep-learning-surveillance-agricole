"""Tableau de bord Streamlit de suivi du pipeline (bonus Tache 3, Partie A.4).

Une petite application web (pas besoin de taper des commandes) qui affiche l'etat du pipeline
deja execute (volumes, taux de rejet, derive detectee...), permet de relancer les tests ou tout
le pipeline d'un clic, et d'ajouter de nouvelles donnees directement depuis le navigateur.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config import load_params

st.set_page_config(page_title="Suivi pipeline - Projet 7", layout="wide")

STAGE_ORDER = [
    "ingest_yield", "ingest_weather", "ingest_ndvi",
    "validate_raw", "clean_yield", "align", "split",
]

UPLOAD_KIND_BY_EXT = {
    "csv": "tabulaire",
    "json": "tabulaire / texte",
    "png": "image",
    "jpg": "image",
    "jpeg": "image",
    "tif": "image",
    "tiff": "image",
    "txt": "texte",
    "md": "texte",
    "wav": "audio",
    "mp3": "audio",
}

STAGE_DIR_PARAM = {
    "raw": "raw_dir",
    "interim": "interim_dir",
    "processed": "processed_dir",
}


# `@st.cache_data(ttl=10)` : Streamlit garde le resultat en memoire 10 secondes au lieu de
# relire les fichiers a chaque interaction de l'utilisateur (page plus reactive).
@st.cache_data(ttl=10)
def load_reports(reports_dir: str) -> dict:
    """Charge le fichier `reports/<etape>_stats.json` de chaque etape du pipeline (s'il existe)
    -- c'est ce que chaque script d'ingestion/nettoyage ecrit automatiquement a chaque execution."""
    reports = {}
    for stage in STAGE_ORDER:
        path = Path(reports_dir) / f"{stage}_stats.json"
        if path.exists():
            reports[stage] = json.loads(path.read_text(encoding="utf-8"))
    return reports


@st.cache_data(ttl=10)
def load_drift(reports_dir: str) -> dict | None:
    """Charge le dernier rapport de derive genere par `make drift` (scripts/detect_drift.py),
    ou `None` si aucun rapport n'a encore ete produit."""
    path = Path(reports_dir) / "drift_report.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def run_tests_readonly() -> tuple[bool, str]:
    """Relance la suite de tests pytest en sous-processus (sans modifier aucune donnee) et
    renvoie si ca a reussi, plus les 3000 derniers caracteres de la sortie a afficher."""
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"], capture_output=True, text=True, timeout=120
    )
    return result.returncode == 0, result.stdout[-3000:]


def run_dvc_add(path: Path) -> tuple[bool, str]:
    """Declare un nouveau fichier de donnees aupres de DVC (`dvc add`), pour qu'il soit suivi/
    versionne comme les autres donnees brutes du pipeline."""
    result = subprocess.run(
        [sys.executable, "-m", "dvc", "add", str(path)],
        capture_output=True, text=True, timeout=60, cwd=PROJECT_ROOT,
    )
    return result.returncode == 0, (result.stdout + result.stderr)[-2000:]


def run_pipeline() -> tuple[bool, str]:
    """Relance tout le pipeline (`dvc repro`) depuis le navigateur -- DVC ne rejoue que les
    etapes impactees par les nouvelles donnees, pas tout depuis zero."""
    result = subprocess.run(
        [sys.executable, "-m", "dvc", "repro"],
        capture_output=True, text=True, timeout=600, cwd=PROJECT_ROOT,
    )
    return result.returncode == 0, (result.stdout + result.stderr)[-5000:]


def preview_uploaded_file(uploaded_file) -> None:
    """Affiche un apercu adapte au type de fichier depose par l'utilisateur (tableau pour un
    CSV, image, lecteur audio, texte brut...) -- juste pour verifier visuellement avant d'enregistrer."""
    ext = uploaded_file.name.rsplit(".", 1)[-1].lower()
    if ext == "csv":
        df = pd.read_csv(uploaded_file)
        st.dataframe(df.head(20), use_container_width=True)
        st.caption(f"{df.shape[0]} lignes, {df.shape[1]} colonnes")
    elif ext in {"png", "jpg", "jpeg", "tif", "tiff"}:
        st.image(uploaded_file, caption=uploaded_file.name, use_container_width=True)
    elif ext in {"wav", "mp3"}:
        st.audio(uploaded_file)
    elif ext == "json":
        st.json(json.loads(uploaded_file.read().decode("utf-8")))
    elif ext in {"txt", "md"}:
        st.text(uploaded_file.read().decode("utf-8", errors="replace")[:3000])
    else:
        st.warning(f"Aperçu non disponible pour .{ext} — le fichier sera quand même sauvegardé tel quel.")
    uploaded_file.seek(0)


def main() -> None:
    """Construit toute la page Streamlit : metriques en haut, tableau des etapes, etat de
    l'alignement, bouton pour relancer les tests, derive detectee, fiche de donnees, et enfin
    la zone d'upload de nouvelles donnees avec relance du pipeline."""
    params = load_params()
    reports_dir = params["paths"]["reports_dir"]

    st.title("Suivi du pipeline DataOps — Projet 7")
    st.caption(
        "Affiche l'etat du pipeline deja execute, et permet d'ajouter de nouvelles donnees "
        "(tous types de fichiers) puis de relancer le pipeline directement depuis cette page."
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

    st.subheader("Cohérence de l'alignement (fips, year)")
    align = reports.get("align")
    if align:
        c1, c2 = st.columns(2)
        c1.metric("Cles (fips, year) communes rendement/NDVI", align.get("n_keys_common"))
        n_lost = (
            len(align.get("keys_lost_from_yield", []))
            + len(align.get("keys_lost_from_ndvi", []))
            + len(align.get("years_missing_weather", []))
        )
        c2.metric("Cles rendement/NDVI perdues + annees sans meteo", n_lost, delta_color="inverse")
        if n_lost == 0:
            st.success("Aucune perte de cle rendement/NDVI, toutes les annees ont leur meteo.")
        else:
            st.error(f"{n_lost} cle(s)/annee(s) perdue(s) - voir reports/align_stats.json")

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

    st.divider()
    st.subheader("Ajouter de nouvelles données (tous types de fichiers, à n'importe quelle étape)")
    st.caption(
        "CSV, images (png/jpg/tif), audio (wav/mp3), texte (txt/md/json)... "
        "Si le fichier remplace une des 3 sources déjà connues du pipeline (rendement, météo, NDVI), "
        "relancer `dvc repro` ci-dessous l'intègre automatiquement, en ne rejouant que les étapes "
        "impactées. Pour un type de donnée totalement nouveau (encore non branché sur le pipeline), "
        "le fichier est bien sauvegardé et prévisualisé ici, mais il faudra écrire un nouveau module "
        "dans `src/ingestion/` (+ un stage dans `dvc.yaml`) pour l'intégrer à l'automatisation."
    )

    stage_choice = st.selectbox("À quelle étape ajouter ce fichier ?", list(STAGE_DIR_PARAM.keys()))
    target_dir = PROJECT_ROOT / params["paths"][STAGE_DIR_PARAM[stage_choice]]

    uploaded = st.file_uploader("Déposer un fichier", type=list(UPLOAD_KIND_BY_EXT.keys()))

    if uploaded is not None:
        ext = uploaded.name.rsplit(".", 1)[-1].lower()
        kind = UPLOAD_KIND_BY_EXT.get(ext, "inconnu")
        st.write(f"Fichier reçu : **{uploaded.name}** ({kind}, {uploaded.size / 1024:.1f} Ko)")
        preview_uploaded_file(uploaded)

        if st.button(f"Enregistrer dans {target_dir}/"):
            target_dir.mkdir(parents=True, exist_ok=True)
            dest = target_dir / uploaded.name
            with open(dest, "wb") as f:
                f.write(uploaded.getbuffer())
            st.success(f"Fichier sauvegardé : {dest}")

            if stage_choice == "raw":
                ok, out = run_dvc_add(dest)
                if ok:
                    st.success(
                        "`dvc add` effectué — pense à committer le fichier .dvc généré avec Git "
                        "(le vrai fichier reste suivi par DVC, jamais par Git directement)."
                    )
                else:
                    st.warning("`dvc add` a échoué (le fichier reste sauvegardé sur disque normalement) :")
                    st.code(out, language="text")

    st.caption("Une fois les nouvelles données en place, relance le pipeline complet :")
    if st.button("Relancer tout le pipeline maintenant (dvc repro)"):
        with st.spinner("Exécution de `dvc repro`... (peut prendre un moment)"):
            ok, out = run_pipeline()
        (st.success if ok else st.error)(
            "Pipeline relancé avec succès." if ok else "Le pipeline a échoué — voir le détail ci-dessous."
        )
        st.code(out, language="text")


if __name__ == "__main__":
    main()
