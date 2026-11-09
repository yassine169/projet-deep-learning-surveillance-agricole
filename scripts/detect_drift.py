"""Detection de derive entre deux versions d'un dataset (bonus DataOps).

Pour chaque colonne numerique commune : test de Kolmogorov-Smirnov (p-value
faible = distributions probablement differentes). Pour chaque colonne
categorielle commune : comparaison des proportions par categorie (ecart max).

Usage :
    # Comparer deux fichiers CSV locaux
    .venv/Scripts/python scripts/detect_drift.py --before A.csv --after B.csv

    # Comparer une version historique (Git) au fichier actuel : la syntaxe
    # "git:<rev>:<chemin>" recupere le contenu via `git show`
    .venv/Scripts/python scripts/detect_drift.py \
        --before "git:a724699:data_clean/dataset_final_projet7.csv" \
        --after data/interim/merged.csv
"""
from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import ks_2samp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import load_params

NUMERIC_COLUMNS_OF_INTEREST = [
    "yield_hg_ha", "rainfall_mm_kaggle", "pesticides_tonnes",
    "avg_temp_kaggle", "avg_temp_nasa", "rainfall_mm_nasa", "ndvi_mean",
]
CATEGORICAL_COLUMNS_OF_INTEREST = ["country", "crop"]

KS_PVALUE_THRESHOLD = 0.05
PROPORTION_DRIFT_THRESHOLD = 0.05  # ecart de proportion max tolere par categorie


def load_dataset(ref: str) -> pd.DataFrame:
    """Charge un CSV local, ou "git:<rev>:<chemin>" pour une version historique Git."""
    if ref.startswith("git:"):
        _, rev, path = ref.split(":", 2)
        content = subprocess.run(
            ["git", "show", f"{rev}:{path}"], capture_output=True, check=True, text=True
        ).stdout
        return pd.read_csv(io.StringIO(content))
    return pd.read_csv(ref)


def compare_numeric(before: pd.DataFrame, after: pd.DataFrame, columns: list[str]) -> dict:
    results = {}
    for col in columns:
        if col not in before.columns or col not in after.columns:
            continue
        stat, pvalue = ks_2samp(before[col].dropna(), after[col].dropna())
        results[col] = {
            "ks_statistic": round(float(stat), 4),
            "p_value": round(float(pvalue), 4),
            "drift_detected": bool(pvalue < KS_PVALUE_THRESHOLD),
            "mean_before": round(float(before[col].mean()), 4),
            "mean_after": round(float(after[col].mean()), 4),
        }
    return results


def compare_categorical(before: pd.DataFrame, after: pd.DataFrame, columns: list[str]) -> dict:
    results = {}
    for col in columns:
        if col not in before.columns or col not in after.columns:
            continue
        prop_before = before[col].value_counts(normalize=True)
        prop_after = after[col].value_counts(normalize=True)
        all_categories = set(prop_before.index) | set(prop_after.index)
        diffs = {
            cat: round(float(prop_after.get(cat, 0.0) - prop_before.get(cat, 0.0)), 4)
            for cat in all_categories
        }
        max_diff = max(abs(d) for d in diffs.values()) if diffs else 0.0
        results[col] = {
            "max_proportion_diff": round(max_diff, 4),
            "drift_detected": bool(max_diff > PROPORTION_DRIFT_THRESHOLD),
            "new_categories": sorted(set(prop_after.index) - set(prop_before.index)),
            "removed_categories": sorted(set(prop_before.index) - set(prop_after.index)),
        }
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--before", required=True, help="CSV ou 'git:<rev>:<chemin>'")
    parser.add_argument("--after", required=True, help="CSV ou 'git:<rev>:<chemin>'")
    parser.add_argument("--out", default=None, help="Chemin du rapport JSON (defaut: reports/drift_report.json)")
    args = parser.parse_args()

    df_before = load_dataset(args.before)
    df_after = load_dataset(args.after)

    print(f"AVANT ({args.before}) : {df_before.shape[0]} lignes, {df_before.shape[1]} colonnes.")
    print(f"APRES ({args.after})  : {df_after.shape[0]} lignes, {df_after.shape[1]} colonnes.")

    numeric_drift = compare_numeric(df_before, df_after, NUMERIC_COLUMNS_OF_INTEREST)
    categorical_drift = compare_categorical(df_before, df_after, CATEGORICAL_COLUMNS_OF_INTEREST)

    any_drift = any(r["drift_detected"] for r in numeric_drift.values()) or any(
        r["drift_detected"] for r in categorical_drift.values()
    )

    print("\n--- Variables numeriques (test de Kolmogorov-Smirnov) ---")
    for col, r in numeric_drift.items():
        flag = "DERIVE DETECTEE" if r["drift_detected"] else "stable"
        print(f"  {col:25s} p={r['p_value']:.4f}  moyenne {r['mean_before']} -> {r['mean_after']}  [{flag}]")

    print("\n--- Variables categorielles (ecart de proportion) ---")
    for col, r in categorical_drift.items():
        flag = "DERIVE DETECTEE" if r["drift_detected"] else "stable"
        print(f"  {col:25s} ecart max={r['max_proportion_diff']}  nouvelles={r['new_categories']}  [{flag}]")

    params = load_params()
    out_path = Path(args.out) if args.out else Path(params["paths"]["reports_dir"]) / "drift_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "before": args.before,
                "after": args.after,
                "numeric": numeric_drift,
                "categorical": categorical_drift,
                "any_drift_detected": any_drift,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nRapport ecrit : {out_path}")
    return 0  # informatif, ne bloque pas le pipeline (contrairement a validate_raw)


if __name__ == "__main__":
    raise SystemExit(main())
