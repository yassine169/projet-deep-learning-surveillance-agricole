"""Demonstration autonome d'un ECHEC CONTROLE du controle qualite (pour l'oral).

Ce script ne modifie AUCUN fichier reel : il charge les vraies donnees,
en fait une copie en memoire, y injecte volontairement un defaut (valeur
manquante ou aberrante), puis relance la validation Pandera dessus pour
montrer que le pipeline s'arrete proprement avec un message explicite -
exactement comme il le ferait sur de vraies donnees corrompues.

Usage :
    .venv/Scripts/python scripts/demo_echec_controle.py
    .venv/Scripts/python scripts/demo_echec_controle.py --defaut aberrant
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from pandera.errors import SchemaErrors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import load_params
from src.validation.schemas import build_weather_schema

BANNER = "=" * 72


def inject_missing_value(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.loc[0, "avg_temp_nasa"] = None
    print(f"[INJECTION] Valeur manquante placee dans avg_temp_nasa, ligne 0 ({df.loc[0, 'country']}, {df.loc[0, 'year']}).")
    return df


def inject_aberrant_value(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.loc[0, "avg_temp_nasa"] = 999.0
    print(f"[INJECTION] Temperature aberrante (999 C) placee ligne 0 ({df.loc[0, 'country']}, {df.loc[0, 'year']}).")
    return df


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--defaut", choices=["manquant", "aberrant"], default="manquant",
        help="Type de defaut a injecter (defaut : 'manquant').",
    )
    args = parser.parse_args()

    print(BANNER)
    print("DEMONSTRATION : echec controle d'un test de qualite (Tache 3)")
    print(BANNER)

    params = load_params()
    df_weather = pd.read_csv(params["paths"]["weather_csv"])
    print(f"\nDonnees meteo reelles chargees : {len(df_weather)} lignes, aucun defaut pour l'instant.")

    df_corrupted = inject_missing_value(df_weather) if args.defaut == "manquant" else inject_aberrant_value(df_weather)

    print("\nRelance de la validation Pandera (src.validation.schemas.build_weather_schema) sur la copie corrompue...\n")
    schema = build_weather_schema(params)
    try:
        schema.validate(df_corrupted, lazy=True)
    except SchemaErrors as exc:
        print(BANNER)
        print("RESULTAT : le pipeline s'ARRETE comme prevu (controle qualite declenche).")
        print(BANNER)
        print(exc.failure_cases.to_string(max_rows=10))
        print(
            "\nEn conditions reelles, dvc repro s'arreterait ici avec un code de sortie "
            "different de 0, et reports/validate_raw_stats.json consignerait l'echec."
        )
        print(f"\nRappel : les donnees reelles sur disque ({params['paths']['weather_csv']}) "
              "n'ont PAS ete modifiees par cette demonstration.")
        return 1

    print("ATTENTION : aucune erreur detectee - le defaut injecte n'a pas ete attrape (ne devrait pas arriver).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
