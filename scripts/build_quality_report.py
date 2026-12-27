"""Bonus Tache 3 : genere un rapport de qualite HTML a partir des statistiques du pipeline.

Ce script relit les fichiers reports/<etape>_stats.json ecrits par chaque etape du
pipeline (volumes, taux de rejet...), dessine quelques graphiques de distribution, et
assemble tout ca dans une page HTML (reports/quality_report.html) via un template
Jinja2. A relancer apres chaque execution du pipeline pour avoir un rapport a jour.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # mode "sans ecran" : on dessine directement dans des fichiers, pas une fenetre
import matplotlib.pyplot as plt
import pandas as pd
from jinja2 import Template

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # pour pouvoir importer "src.*" depuis scripts/

from src.common.config import load_params

# Ordre d'affichage des etapes du pipeline dans le tableau du rapport
STAGE_ORDER = [
    "ingest_yield", "ingest_weather", "ingest_ndvi",
    "validate_raw", "clean_yield", "align", "split",
]

# Gabarit Jinja2 de la page HTML du rapport (les {{ ... }} sont remplaces par les vraies
# valeurs au moment du rendu, voir Template(TEMPLATE).render(...) dans main()).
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
<p style="font-size:0.85rem;color:#555;">Note : le taux de rejet sur <code>align</code>
reflète la restriction aux comtes/annees communs au rendement et au NDVI (la meteo est
jointe sur l'annee seule, voir <code>docs/DATA_CARD.md</code>).</p>

<h2>Decoupage train/val/test (par comte)</h2>
<table>
<tr><th>Ensemble</th><th>Lignes</th><th>Comtes (fips)</th></tr>
<tr><td>train</td><td>{{ split.n_train }}</td><td>{{ split.train_entities }}</td></tr>
<tr><td>val</td><td>{{ split.n_val }}</td><td>{{ split.val_entities }}</td></tr>
<tr><td>test</td><td>{{ split.n_test }}</td><td>{{ split.test_entities }}</td></tr>
</table>

<h2>Distributions (dataset final fusionne)</h2>
<div class="figures">
  <img src="figures/dist_yield.png" alt="Distribution du rendement">
  <img src="figures/dist_ndvi.png" alt="Distribution du NDVI (juillet)">
  <img src="figures/dist_weather.png" alt="Distribution de la temperature">
  <img src="figures/yield_by_county.png" alt="Rendement par comte">
</div>

<h2>Couverture de l'alignement (cles fips/year)</h2>
<p>{{ align.n_keys_common }} cles communes au rendement et au NDVI (sur
{{ align.n_keys_yield }} cote rendement, {{ align.n_keys_ndvi }} cote NDVI).</p>
<p>Cles rendement perdues sans correspondance NDVI : {{ align.keys_lost_from_yield|length }}.
Cles NDVI perdues : {{ align.keys_lost_from_ndvi|length }}.
Annees sans meteo correspondante : {{ align.years_missing_weather|length }}.
{% if align.keys_lost_from_yield|length == 0 and align.keys_lost_from_ndvi|length == 0 and align.years_missing_weather|length == 0 %}
<span class="ok">Aucune perte de cle, toutes les modalites couvrent le meme perimetre.</span>
{% endif %}</p>

<footer>Rapport genere automatiquement par scripts/build_quality_report.py — a chaque execution du pipeline.</footer>
</body>
</html>
"""


def load_stage_report(reports_dir: Path, stage: str) -> dict:
    """Lit le fichier reports/<stage>_stats.json d'une etape et prepare ses infos pour le template.

    Si le fichier n'existe pas encore (etape jamais executee), renvoie des valeurs par
    defaut a zero plutot que de planter.
    """
    path = reports_dir / f"{stage}_stats.json"
    if not path.exists():
        return {"stage": stage, "n_in": 0, "n_out": 0, "rejection_rate": 0.0, "details": "(absent)"}
    data = json.loads(path.read_text(encoding="utf-8"))
    # Les cles "extra" (specifiques a chaque etape) sont resumees en une seule chaine "details"
    extra_keys = [k for k in data if k not in ("stage", "n_in", "n_out", "rejection_rate")]
    details = ", ".join(f"{k}={data[k]}" for k in extra_keys if not isinstance(data[k], list))
    return {**data, "details": details[:200]}


def build_figures(params: dict, figures_dir: Path) -> None:
    """Dessine 4 graphiques simples (distributions + rendement par comte) et les sauvegarde en PNG."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(params["paths"]["merged_csv"], dtype={"fips": str})

    # Histogramme du rendement (variable cible)
    plt.figure(figsize=(5, 3.5))
    df["yield_bu_ac"].hist(bins=30, color="#2d6a4f")
    plt.title("Distribution du rendement (bu/acre, mais)")
    plt.xlabel("yield_bu_ac")
    plt.tight_layout()
    plt.savefig(figures_dir / "dist_yield.png", dpi=110)
    plt.close()

    # Histogramme du NDVI (on prend juillet si dispo, sinon la premiere colonne ndvi_* trouvee)
    ndvi_mid_season_col = "ndvi_07" if "ndvi_07" in df.columns else next(
        (c for c in df.columns if c.startswith("ndvi_")), None
    )
    plt.figure(figsize=(5, 3.5))
    if ndvi_mid_season_col:
        df[ndvi_mid_season_col].dropna().hist(bins=20, color="#52b788")
    plt.title(f"Distribution du NDVI ({ndvi_mid_season_col}, SIMULE si ndvi.source=simulated)")
    plt.xlabel(ndvi_mid_season_col or "ndvi")
    plt.tight_layout()
    plt.savefig(figures_dir / "dist_ndvi.png", dpi=110)
    plt.close()

    # Histogramme de la temperature moyenne (meteo)
    plt.figure(figsize=(5, 3.5))
    df["avg_temp_nasa"].hist(bins=20, color="#1b4332")
    plt.xlabel("avg_temp_nasa")
    plt.title("Distribution de la temperature annuelle (NASA POWER)")
    plt.tight_layout()
    plt.savefig(figures_dir / "dist_weather.png", dpi=110)
    plt.close()

    # Rendement moyen par comte, trie du plus petit au plus grand
    plt.figure(figsize=(6, 3.5))
    df.groupby("fips")["yield_bu_ac"].mean().sort_values().plot(kind="bar", color="#74c69d")
    plt.title("Rendement moyen par comte (fips)")
    plt.ylabel("yield_bu_ac (moyenne)")
    plt.tight_layout()
    plt.savefig(figures_dir / "yield_by_county.png", dpi=110)
    plt.close()


def main() -> None:
    """Assemble le rapport complet : lit les stats de chaque etape, dessine les figures,
    remplit le gabarit HTML, et ecrit reports/quality_report.html."""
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
