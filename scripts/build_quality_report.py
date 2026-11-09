"""Genere reports/quality_report.html a partir des JSON de reports/ et des
donnees traitees - rapport de qualite HTML automatique (bonus DataOps).

Usage : .venv/Scripts/python scripts/build_quality_report.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # pas d'affichage - on sauvegarde juste des PNG
import matplotlib.pyplot as plt
import pandas as pd
from jinja2 import Template

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import load_params

STAGE_ORDER = [
    "ingest_yield", "ingest_weather", "ingest_ndvi",
    "validate_raw", "clean_yield", "align", "split",
]

TEMPLATE = """<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<title>Rapport de qualite - Projet 7</title>
<style>
  body { font-family: -apple-system, Segoe UI, Arial, sans-serif; margin: 2rem; color: #1a1a1a; background: #fafafa; }
  h1 { color: #1b4332; }
  h2 { border-bottom: 2px solid #d8e2dc; padding-bottom: 4px; margin-top: 2.5rem; }
  table { border-collapse: collapse; width: 100%; margin: 1rem 0; background: white; }
  th, td { border: 1px solid #ddd; padding: 8px 12px; text-align: left; font-size: 0.92rem; }
  th { background: #1b4332; color: white; }
  tr:nth-child(even) { background: #f2f6f4; }
  .warn { color: #b3261e; font-weight: bold; }
  .ok { color: #2d6a4f; font-weight: bold; }
  .figures { display: flex; flex-wrap: wrap; gap: 1rem; }
  .figures img { max-width: 420px; border: 1px solid #ddd; border-radius: 4px; }
  code { background: #eee; padding: 1px 5px; border-radius: 3px; }
  footer { margin-top: 3rem; color: #777; font-size: 0.85rem; }
</style>
</head>
<body>
<h1>Rapport de qualite du pipeline — Projet 7</h1>
<p>Genere le {{ generated_at }}. Config : NDVI = <code>{{ ndvi_source }}</code>
{% if ndvi_source == "simulated" %}<span class="warn">(donnee simulee, pas une mesure reelle)</span>{% endif %}.</p>

<h2>Volumes et taux de rejet par etape</h2>
<table>
<tr><th>Etape</th><th>Entree</th><th>Sortie</th><th>Taux de rejet</th><th>Details</th></tr>
{% for s in stages %}
<tr>
  <td>{{ s.stage }}</td>
  <td>{{ s.n_in }}</td>
  <td>{{ s.n_out }}</td>
  <td class="{{ 'warn' if s.rejection_rate > 0.1 else 'ok' }}">{{ "%.2f"|format(s.rejection_rate * 100) }}%</td>
  <td>{{ s.details }}</td>
</tr>
{% endfor %}
</table>
<p style="font-size:0.85rem;color:#555;">Note : les taux eleves sur <code>clean_yield</code>
et <code>align</code> ne sont pas des anomalies de qualite — ils reflètent le filtrage
volontaire aux 4 pays configures (<code>clean_yield</code>) et la restriction aux annees
communes aux 3 modalites (<code>align</code>), voir <code>docs/DATA_CARD.md</code>.</p>

<h2>Decoupage train/val/test</h2>
<table>
<tr><th>Ensemble</th><th>Lignes</th><th>Annees</th></tr>
<tr><td>train</td><td>{{ split.n_train }}</td><td>{{ split.train_years }}</td></tr>
<tr><td>val</td><td>{{ split.n_val }}</td><td>{{ split.val_years }}</td></tr>
<tr><td>test</td><td>{{ split.n_test }}</td><td>{{ split.test_years }}</td></tr>
</table>

<h2>Distributions (dataset final fusionne)</h2>
<div class="figures">
  <img src="figures/dist_yield.png" alt="Distribution du rendement">
  <img src="figures/dist_ndvi.png" alt="Distribution du NDVI">
  <img src="figures/dist_weather.png" alt="Comparaison meteo Kaggle vs NASA">
  <img src="figures/countries_crops.png" alt="Repartition pays/cultures">
</div>

<h2>Couverture de l'alignement (cles country/year)</h2>
<p>{{ align.n_keys_common }} cles communes aux 3 modalites (sur
{{ align.n_keys_yield }} cote rendement, {{ align.n_keys_weather }} cote meteo,
{{ align.n_keys_ndvi }} cote NDVI).</p>
<p>Cles meteo perdues sans correspondance : {{ align.keys_lost_from_weather|length }}.
Cles NDVI perdues : {{ align.keys_lost_from_ndvi|length }}.
{% if align.keys_lost_from_weather|length == 0 and align.keys_lost_from_ndvi|length == 0 %}
<span class="ok">Aucune perte cote meteo/NDVI (le bug "cle perdue silencieusement" de la Tache 2 est corrige).</span>
{% endif %}</p>

<footer>Rapport genere automatiquement par scripts/build_quality_report.py — a chaque execution du pipeline.</footer>
</body>
</html>
"""


def load_stage_report(reports_dir: Path, stage: str) -> dict:
    path = reports_dir / f"{stage}_stats.json"
    if not path.exists():
        return {"stage": stage, "n_in": 0, "n_out": 0, "rejection_rate": 0.0, "details": "(absent)"}
    data = json.loads(path.read_text(encoding="utf-8"))
    extra_keys = [k for k in data if k not in ("stage", "n_in", "n_out", "rejection_rate")]
    details = ", ".join(f"{k}={data[k]}" for k in extra_keys if not isinstance(data[k], list))
    return {**data, "details": details[:200]}


def build_figures(params: dict, figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(params["paths"]["merged_csv"])

    plt.figure(figsize=(5, 3.5))
    df["yield_hg_ha"].hist(bins=30, color="#2d6a4f")
    plt.title("Distribution du rendement (hg/ha)")
    plt.xlabel("yield_hg_ha")
    plt.tight_layout()
    plt.savefig(figures_dir / "dist_yield.png", dpi=110)
    plt.close()

    plt.figure(figsize=(5, 3.5))
    df["ndvi_mean"].hist(bins=20, color="#52b788")
    plt.title("Distribution du NDVI (SIMULE si ndvi.source=simulated)")
    plt.xlabel("ndvi_mean")
    plt.tight_layout()
    plt.savefig(figures_dir / "dist_ndvi.png", dpi=110)
    plt.close()

    plt.figure(figsize=(5, 3.5))
    plt.scatter(df["avg_temp_kaggle"], df["avg_temp_nasa"], alpha=0.4, s=12, color="#1b4332")
    plt.xlabel("avg_temp_kaggle")
    plt.ylabel("avg_temp_nasa")
    plt.title("Temperature : Kaggle vs NASA POWER")
    plt.tight_layout()
    plt.savefig(figures_dir / "dist_weather.png", dpi=110)
    plt.close()

    plt.figure(figsize=(5, 3.5))
    df.groupby("country")["crop"].nunique().plot(kind="bar", color="#74c69d")
    plt.title("Nombre de cultures distinctes par pays")
    plt.ylabel("n_cultures")
    plt.tight_layout()
    plt.savefig(figures_dir / "countries_crops.png", dpi=110)
    plt.close()


def main() -> None:
    params = load_params()
    reports_dir = Path(params["paths"]["reports_dir"])

    stages = [load_stage_report(reports_dir, s) for s in STAGE_ORDER]

    split_report = json.loads((reports_dir / "split_stats.json").read_text(encoding="utf-8"))
    align_report = json.loads((reports_dir / "align_stats.json").read_text(encoding="utf-8"))

    build_figures(params, reports_dir / "figures")

    html = Template(TEMPLATE).render(
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        ndvi_source=params["ndvi"]["source"],
        stages=stages,
        split=split_report,
        align=align_report,
    )

    out_path = reports_dir / "quality_report.html"
    out_path.write_text(html, encoding="utf-8")
    print(f"Rapport genere : {out_path}")


if __name__ == "__main__":
    main()
