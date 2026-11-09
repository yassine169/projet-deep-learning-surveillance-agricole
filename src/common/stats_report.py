"""Ecrit un petit rapport JSON par etape du pipeline (observabilite / tracabilite).

Chaque etape appelle write_stage_report(...) pour enregistrer : volumes en
entree/sortie, taux de rejet, et quelques statistiques libres (distributions,
cles perdues...). Ces fichiers alimentent reports/quality_report.html (etape 13).

Volontairement SANS horodatage dans le contenu : ces fichiers sont des sorties
DVC versionnees (dvc.yaml), dont le hash doit ne changer que si les DONNEES
changent - pas a chaque execution. L'horodatage existe deja, par ligne, dans
les logs structures (logs/<etape>.log, voir logging_utils.py) ; le dupliquer
ici ferait croire a DVC que l'etape a change alors que seul le temps a passe,
et forcerait des re-executions en cascade inutiles.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_stage_report(
    reports_dir: str | Path,
    stage: str,
    n_in: int,
    n_out: int,
    extra: dict[str, Any] | None = None,
) -> Path:
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    rejection_rate = 0.0 if n_in == 0 else round(1 - (n_out / n_in), 4)
    payload: dict[str, Any] = {
        "stage": stage,
        "n_in": n_in,
        "n_out": n_out,
        "rejection_rate": rejection_rate,
    }
    if extra:
        payload.update(extra)

    out_path = reports_dir / f"{stage}_stats.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return out_path
