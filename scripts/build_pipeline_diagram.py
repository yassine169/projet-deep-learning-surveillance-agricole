"""Script qui dessine (avec matplotlib) le schema du pipeline DataOps de la Tache 3.

Comme pour les autres scripts build_*_diagram.py : on place des rectangles relies par
des fleches pour montrer les 8 etapes du pipeline (collecte, validation, nettoyage,
jointure, decoupage, tests) et comment DVC les enchaine. Sauvegarde en PNG.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # mode "sans ecran" : on dessine directement dans un fichier, pas une fenetre
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

OUT_PATH = "docs/figures/pipeline_dataops.png"


def box(ax, xy, w, h, text, color="#d8e2dc", fontsize=8.5, edgecolor="#1b4332"):
    """Dessine un rectangle arrondi avec du texte dedans (une "etape" du pipeline)."""
    rect = mpatches.FancyBboxPatch(
        xy, w, h, boxstyle="round,pad=0.02,rounding_size=0.04",
        linewidth=1.3, edgecolor=edgecolor, facecolor=color,
    )
    ax.add_patch(rect)
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=fontsize)


def arrow(ax, start, end, color="#1b4332", style="-|>"):
    """Dessine une fleche entre deux points (pour montrer l'ordre des etapes)."""
    ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle=style, color=color, lw=1.3))


def main() -> None:
    """Place toutes les etapes et fleches du pipeline, puis sauvegarde l'image finale."""
    fig, ax = plt.subplots(figsize=(12, 6.5))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 6.5)
    ax.axis("off")

    y_row = 4.8
    # Rangee du haut : les 3 etapes de collecte (une par modalite/source de donnees)
    box(ax, (0.2, y_row), 1.7, 1.0, "ingest_yield\n(USDA NASS)", color="#fde8d7")
    box(ax, (2.2, y_row), 1.7, 1.0, "ingest_weather\n(NASA POWER)", color="#fde8d7")
    box(ax, (4.2, y_row), 1.7, 1.0, "ingest_ndvi\n(Earth Engine,\nsimule / reel)", color="#fde8d7")

    # Etape intermediaire : on verifie le schema des donnees brutes avant de continuer
    box(ax, (2.2, 3.1), 1.7, 1.0, "validate_raw\n(Pandera)", color="#f6d6d6")

    # Rangee du bas : nettoyage, jointure des 3 sources, puis decoupage train/val/test
    box(ax, (0.2, 1.4), 1.7, 1.0, "clean_yield\n(dedup, filtre\ncomtes agreges)", color="#d7e8fd")
    box(ax, (2.2, 1.4), 1.7, 1.0, "align\n(jointure + compte\ncles perdues)", color="#d7e8fd")
    box(ax, (4.2, 1.4), 1.7, 1.0, "split\n(par comte,\nnorm. train-only)", color="#d7e8fd")

    # Derniere etape : tous les tests qualite automatiques tournent sur les donnees finales
    box(ax, (6.5, 1.4), 1.7, 1.0, "test\n(pytest, 33 tests)", color="#cdeac0")

    # A droite : les sorties produites en continu (rapports, logs, qualite) et la CI
    box(ax, (9.0, 3.6), 2.0, 1.0, "reports/*.json\n+ logs/*.log", color="#fff2cc")
    box(ax, (9.0, 1.4), 2.0, 1.0, "quality_report.html\n+ figures", color="#fff2cc")
    box(ax, (9.0, 5.2), 2.2, 0.9, "CI GitHub Actions\n(echantillon reduit)", color="#e5d4ef")

    arrow(ax, (1.05, 4.8), (2.6, 4.1))
    arrow(ax, (3.05, 4.8), (3.05, 4.1))
    arrow(ax, (5.05, 4.8), (3.5, 4.1))

    arrow(ax, (2.6, 3.1), (1.05, 2.4))
    arrow(ax, (3.05, 3.1), (3.05, 2.4))

    arrow(ax, (1.9, 1.9), (2.2, 1.9))
    arrow(ax, (3.9, 1.9), (4.2, 1.9))
    arrow(ax, (5.9, 1.9), (6.5, 1.9))

    arrow(ax, (8.2, 1.9), (9.0, 1.9), style="-|>")
    arrow(ax, (7.3, 2.4), (9.0, 3.9), style="-|>")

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
