"""Tache 5, Partie C : etude d'ablation.

Une "ablation" = on retire ou on remplace UN SEUL composant du modele a la fois (une
modalite, le module de fusion, une regularisation...) et on regarde de combien la
performance se degrade. Ca permet de prouver que chaque composant sert vraiment a
quelque chose, plutot que de juste affirmer "notre architecture est la meilleure".

Ce script ne reentraine rien lui-meme : il relit les resultats (sur 5 graines) deja
produits par les differentes variantes de modele (chacune = le modele complet avec UN
composant different ou retire) et construit un tableau comparatif.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import load_params
from src.common.logging_utils import get_logger

STAGE = "ablation_report"

REFERENCE_VARIANT = "fusion_retenue"

# Chaque ligne : (description lisible, nom de la variante de modele a comparer, categorie).
# Par exemple "unimodal_weather" EST l'ablation "on retire comte et NDVI, il ne reste que
# la meteo" -- pas besoin de reentrainer un modele special, la variante unimodale existe deja.
ROWS = [
    ("Modele complet (fusion_retenue)", "fusion_retenue", None),
    ("Sans comte (meteo+ndvi retires -> meteo seule)", "unimodal_weather", "retrait modalite"),
    ("Sans meteo (-> ndvi seule)", "unimodal_ndvi", "retrait modalite"),
    ("Sans ndvi (-> comte seul)", "unimodal_county", "retrait modalite"),
    ("Fusion retenue -> concatenation", "fusion_simple", "fusion"),
    ("Fusion retenue -> fusion tardive", "fusion_retenue_late", "fusion"),
    ("Sans modality dropout", "fusion_retenue_no_moddrop", "regularisation"),
    ("Sans county UNK dropout (composant propre a notre architecture)", "fusion_retenue_no_countyunk", "regularisation"),
]

NOT_APPLICABLE_ROWS = [
    {
        "configuration": "Sans pertes auxiliaires",
        "statut": "non applicable",
        "justification": (
            "Aucune perte auxiliaire n'est utilisee dans notre architecture (lambda=0 par defaut, "
            "voir docs/partie_B_fusion.md section 4.4) -- rien a retirer."
        ),
    },
    {
        "configuration": "Encodeurs figes vs affines",
        "statut": "non applicable",
        "justification": (
            "Nos encodeurs (embedding comte, MLP meteo/ndvi) sont tous entraines de zero, pas "
            "pre-entraines -- il n'y a pas d'encodeur a figer/degeler (deja note Tache 4, Partie C.3)."
        ),
    },
]


def load_seed_scores(reports_dir: Path, variant: str) -> list[float]:
    """Relit, pour une variante de modele donnee, le RMSE de test obtenu sur chacune des
    graines d'entrainement (5 graines) deja enregistrees par `src/train.py` dans
    `reports/train_<variant>_seeds.json`."""
    data = json.loads((reports_dir / f"train_{variant}_seeds.json").read_text(encoding="utf-8"))
    return [s["test_rmse"] for s in data["seeds"]]


def run(config_path: str = "configs/params.yaml") -> None:
    """Construit le tableau d'ablation complet : pour chaque configuration (ligne de
    `ROWS`), calcule la moyenne/ecart-type du RMSE sur les 5 graines et l'ecart par
    rapport au modele complet (`fusion_retenue`), puis ecrit tout dans
    `reports/ablation_table.json`."""
    params = load_params(config_path)
    logger = get_logger(STAGE, params)
    reports_dir = Path(params["paths"]["reports_dir"])

    reference_scores = load_seed_scores(reports_dir, REFERENCE_VARIANT)
    reference_mean = float(np.mean(reference_scores))

    rows_out = []
    for label, variant, category in ROWS:
        scores = load_seed_scores(reports_dir, variant)
        mean_rmse = float(np.mean(scores))
        std_rmse = float(np.std(scores))
        delta = round(mean_rmse - reference_mean, 4)
        rows_out.append(
            {
                "configuration": label,
                "variant": variant,
                "categorie": category,
                "rmse_test_mean": round(mean_rmse, 4),
                "rmse_test_std": round(std_rmse, 4),
                "ecart_vs_modele_complet": delta if variant != REFERENCE_VARIANT else 0.0,
                "n_graines": len(scores),
            }
        )
        logger.info("[ablation] %s : RMSE=%.3f +/- %.3f (ecart=%+.3f)", label, mean_rmse, std_rmse, delta)

    output = {"reference_variant": REFERENCE_VARIANT, "rows": rows_out, "non_applicable": NOT_APPLICABLE_ROWS}
    out_path = reports_dir / "ablation_table.json"
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Tableau d'ablation ecrit : %s", out_path)


if __name__ == "__main__":
    run()
