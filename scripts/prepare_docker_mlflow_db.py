"""Tache 6, Partie C : prepare une copie de la base MLflow utilisable DANS un conteneur Docker.

MLflow stocke ses metadonnees dans mlflow.db (SQLite) et enregistre, pour chaque
experience/run/modele, le chemin ABSOLU des artefacts sur la machine qui a fait
l'entrainement (ex. "file:///C:/Users/.../mlruns/..."). Ce chemin n'a aucun sens une
fois le conteneur demarre (systeme de fichiers Linux isole). Ce script copie donc
mlflow.db vers docker/mlflow/mlflow_docker.db et reecrit ces chemins pour qu'ils
pointent vers le dossier monte dans le conteneur, SANS toucher au mlflow.db original
utilise par la machine hote.
"""

from __future__ import annotations

import re
import shutil
import sqlite3
from pathlib import Path

SOURCE_DB = Path("mlflow.db")
DEST_DB = Path("docker/mlflow/mlflow_docker.db")
CONTAINER_MLRUNS_URI = "file:///mlflow/mlruns"

# Pour chaque table de la base MLflow, les colonnes qui contiennent un chemin de fichier a reecrire
PATH_TABLES = {
    "experiments": ["artifact_location"],
    "runs": ["artifact_uri"],
    # "storage_location", quand renseignee, prime sur "source" pour la resolution de
    # telechargement (voir SqlAlchemyStore.get_model_version_download_uri) -- les deux
    # doivent etre reecrites.
    "model_versions": ["source", "storage_location"],
}


def _detect_host_prefix(conn: sqlite3.Connection) -> str | None:
    """Devine le prefixe de chemin utilise par la machine hote (ex. "file:///C:/.../mlruns")
    en regardant le premier enregistrement d'experience trouve dans la base."""
    cur = conn.execute("SELECT artifact_location FROM experiments LIMIT 1")
    row = cur.fetchone()
    if row is None:
        return None
    match = re.match(r"(file:///.*?/mlruns)", row[0])
    return match.group(1) if match else None


def main() -> None:
    """Le backend store MLflow (sqlite) enregistre les chemins d'artefacts en ABSOLU, au
    format de la machine qui a fait l'entrainement (ex. file:///C:/Users/.../mlruns/...).
    Ces chemins ne resolvent pas depuis un conteneur Docker (filesystem Linux isole). On
    genere donc une copie du registre dont les chemins pointent vers le point de montage
    du conteneur (/mlflow/mlruns), tout en laissant mlflow.db (utilise par le host) intact."""
    if not SOURCE_DB.exists():
        raise SystemExit(f"{SOURCE_DB} introuvable -- executez d'abord l'entrainement/registration.")

    DEST_DB.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SOURCE_DB, DEST_DB)  # on travaille sur la copie, jamais sur mlflow.db original

    conn = sqlite3.connect(DEST_DB)
    try:
        host_prefix = _detect_host_prefix(conn)
        if host_prefix is None:
            print("Aucun chemin d'artefact trouve dans experiments -- rien a reecrire.")
            return

        total_updated = 0
        # Remplace, table par table et colonne par colonne, le prefixe "machine hote" par
        # le prefixe "dossier monte dans le conteneur" (SQL REPLACE + LIKE pour filtrer les lignes concernees)
        for table, columns in PATH_TABLES.items():
            for column in columns:
                cur = conn.execute(
                    f"UPDATE {table} SET {column} = REPLACE({column}, ?, ?) "
                    f"WHERE {column} LIKE ?",
                    (host_prefix, CONTAINER_MLRUNS_URI, f"{host_prefix}%"),
                )
                total_updated += cur.rowcount
        conn.commit()
        print(f"Prefixe hote detecte : {host_prefix}")
        print(f"Prefixe conteneur    : {CONTAINER_MLRUNS_URI}")
        print(f"{total_updated} lignes reecrites dans {DEST_DB}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
