"""Genere le schema du pipeline DataOps (docs/figures/pipeline_dataops.png)
pour le rapport final (Partie A). Boites/fleches matplotlib.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

OUT_PATH = "docs/figures/pipeline_dataops.png"


def box(ax, xy, w, h, text, color="#d8e2dc", fontsize=8.5, edgecolor="#1b4332"):
    rect = mpatches.FancyBboxPatch(
        xy, w, h, boxstyle="round,pad=0.02,rounding_size=0.04",
        linewidth=1.3, edgecolor=edgecolor, facecolor=color,
    )
    ax.add_patch(rect)
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=fontsize)


def arrow(ax, start, end, color="#1b4332", style="-|>"):
    ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle=style, color=color, lw=1.3))


def main() -> None:
    fig, ax = plt.subplots(figsize=(12, 6.5))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 6.5)
    ax.axis("off")

    y_row = 4.8
    box(ax, (0.2, y_row), 1.7, 1.0, "ingest_yield\n(Kaggle, dvc add)", color="#fde8d7")
    box(ax, (2.2, y_row), 1.7, 1.0, "ingest_weather\n(NASA POWER)", color="#fde8d7")
    box(ax, (4.2, y_row), 1.7, 1.0, "ingest_ndvi\n(simule / reel)", color="#fde8d7")

    box(ax, (2.2, 3.1), 1.7, 1.0, "validate_raw\n(Pandera)", color="#f6d6d6")

    box(ax, (0.2, 1.4), 1.7, 1.0, "clean_yield\n(dedup, filtre pays)", color="#d7e8fd")
    box(ax, (2.2, 1.4), 1.7, 1.0, "align\n(jointure + compte\ncles perdues)", color="#d7e8fd")
    box(ax, (4.2, 1.4), 1.7, 1.0, "split\n(par annee,\nnorm. train-only)", color="#d7e8fd")

    box(ax, (6.5, 1.4), 1.7, 1.0, "test\n(pytest, 31 tests)", color="#cdeac0")

    box(ax, (9.0, 3.6), 2.0, 1.0, "reports/*.json\n+ logs/*.log", color="#fff2cc")
    box(ax, (9.0, 1.4), 2.0, 1.0, "quality_report.html\n+ figures", color="#fff2cc")
    box(ax, (9.0, 5.2), 2.2, 0.9, "CI GitHub Actions\n(echantillon reduit)", color="#e5d4ef")

    # fleches ingestion -> validate
    arrow(ax, (1.05, 4.8), (2.6, 4.1))
    arrow(ax, (3.05, 4.8), (3.05, 4.1))
    arrow(ax, (5.05, 4.8), (3.5, 4.1))

    # validate -> clean/align
    arrow(ax, (2.6, 3.1), (1.05, 2.4))
    arrow(ax, (3.05, 3.1), (3.05, 2.4))

    # clean -> align -> split -> test
    arrow(ax, (1.9, 1.9), (2.2, 1.9))
    arrow(ax, (3.9, 1.9), (4.2, 1.9))
    arrow(ax, (5.9, 1.9), (6.5, 1.9))

    # vers reports
    arrow(ax, (8.2, 1.9), (9.0, 1.9), style="-|>")
    arrow(ax, (7.3, 2.4), (9.0, 3.9), style="-|>")

    # CI englobe tout (fleche symbolique)
    arrow(ax, (10.0, 5.2), (7.3, 2.4), style="-|>", color="#6a4c93")

    ax.annotate(
        "dvc repro (une seule commande)\n= toutes les etapes ci-dessous, dans l'ordre,\n"
        "seules les etapes impactees par un changement sont rejouees",
        xy=(0.2, 0.2), fontsize=9.5, style="italic", color="#444",
    )

    ax.set_title(
        "Pipeline DataOps (Partie A) — 8 etapes orchestrees par DVC",
        fontsize=12,
    )

    fig.tight_layout()
    fig.savefig(OUT_PATH, dpi=130)
    print(f"Diagramme sauvegarde : {OUT_PATH}")


if __name__ == "__main__":
    main()
