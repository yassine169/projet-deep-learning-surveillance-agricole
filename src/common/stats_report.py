"""Ecrit un petit rapport JSON apres chaque etape du pipeline (reports/<etape>_stats.json).

C'est ce qui permet l'"observabilite" demandee par la Tache 3 : on peut ouvrir ces fichiers
pour voir combien de lignes sont entrees/sorties de chaque etape, sans relire les logs.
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
    """Sauvegarde un resume (volumes avant/apres, taux de rejet, infos supplementaires)
    dans reports/<stage>_stats.json et renvoie le chemin du fichier cree."""
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Part des lignes perdues entre l'entree et la sortie de l'etape (0 si rien n'entrait).
    rejection_rate = 0.0 if n_in == 0 else round(1 - (n_out / n_in), 4)
    payload: dict[str, Any] = {
        "stage": stage,
        "n_in": n_in,
        "n_out": n_out,
        "rejection_rate": rejection_rate,
    }
    if extra:
        # Chaque etape peut ajouter ses propres informations (ex. nombre de comtes,
        # cles perdues a la fusion...).
        payload.update(extra)

    out_path = reports_dir / f"{stage}_stats.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return out_path
