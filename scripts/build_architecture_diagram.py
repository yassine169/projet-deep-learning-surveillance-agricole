"""Genere le schema d'architecture de fusion (docs/figures/architecture_fusion.png)
pour le rapport de la Partie B. Boites/fleches matplotlib (pas de dependance
Graphviz/mermaid-cli, voir docs/justification_outils.md).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

OUT_PATH = "docs/figures/architecture_fusion.png"


def box(ax, xy, w, h, text, color="#d8e2dc", fontsize=9, edgecolor="#1b4332"):
    rect = mpatches.FancyBboxPatch(
        xy, w, h, boxstyle="round,pad=0.02,rounding_size=0.05",
        linewidth=1.4, edgecolor=edgecolor, facecolor=color,
    )
    ax.add_patch(rect)
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=fontsize, wrap=True)


def arrow(ax, start, end, color="#1b4332"):
    ax.annotate(
        "", xy=end, xytext=start,
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4, shrinkA=2, shrinkB=2),
    )


def main() -> None:
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 7)
    ax.axis("off")

    # --- Entrees ---
    box(ax, (0.3, 5.6), 2.0, 0.8, "Culture\n(categoriel : crop)", color="#fde8d7")
    box(ax, (0.3, 4.4), 2.0, 0.8, "Pays\n(categoriel : country)", color="#fde8d7")
    box(ax, (0.3, 2.6), 2.4, 1.4, "Meteo (continu)\nrainfall_kaggle, rainfall_nasa,\navg_temp_kaggle, avg_temp_nasa,\npesticides_tonnes", color="#d7e8fd")
    box(ax, (0.3, 0.9), 2.4, 1.2, "NDVI (continu)\nndvi_mean\n(simule par defaut)", color="#d7e8fd")

    # --- Encodeurs ---
    box(ax, (3.3, 5.6), 1.9, 0.8, "Embedding\ncrop (d=8)", color="#b7d6c2")
    box(ax, (3.3, 4.4), 1.9, 0.8, "Embedding\ncountry (d=4)", color="#b7d6c2")
    box(ax, (3.3, 2.6), 2.1, 1.4, "Encodeur meteo\nMLP dense\n(5 -> 16 -> 16)", color="#b7d6c2")
    box(ax, (3.3, 0.9), 2.1, 1.2, "Encodeur NDVI\nMLP dense\n(1 -> 8)", color="#b7d6c2")

    # --- Masque modalite manquante ---
    box(ax, (3.3, 2.0), 2.1, 0.45, "masque_meteo (0/1)", color="#f6d6d6", fontsize=7.5)
    box(ax, (3.3, 0.5), 2.1, 0.3, "masque_ndvi (0/1)", color="#f6d6d6", fontsize=7.5)

    # --- FiLM ---
    box(ax, (6.3, 3.2), 2.3, 1.5, "Module de fusion\nFiLM(crop,country -> gamma,beta)\n+ GMU (porte apprise)\nsur [h_meteo ; h_ndvi]", color="#cdeac0")

    # --- Tete ---
    box(ax, (9.1, 3.4), 1.6, 1.0, "Tete MLP\n(dense -> 1)", color="#ffe0a3")
    box(ax, (9.1, 5.0), 1.6, 0.8, "y_hat\n(rendement)", color="#ffd166", edgecolor="#b3261e")

    # --- Fleches entrees -> encodeurs ---
    arrow(ax, (2.3, 6.0), (3.3, 6.0))
    arrow(ax, (2.3, 4.8), (3.3, 4.8))
    arrow(ax, (2.7, 3.3), (3.3, 3.3))
    arrow(ax, (2.7, 1.5), (3.3, 1.5))

    # --- Fleches encodeurs -> fusion ---
    arrow(ax, (5.2, 6.0), (6.3, 4.4))
    arrow(ax, (5.2, 4.8), (6.3, 4.2))
    arrow(ax, (5.4, 3.3), (6.3, 3.9))
    arrow(ax, (5.4, 1.5), (6.3, 3.5))

    # --- Fusion -> tete -> sortie ---
    arrow(ax, (8.6, 3.9), (9.1, 3.9))
    arrow(ax, (9.9, 4.4), (9.9, 5.0))

    ax.set_title(
        "Architecture de fusion intermediaire retenue (Partie B.3)\n"
        "Encodeurs legers par modalite + FiLM (crop/country conditionnent la meteo/NDVI) + porte GMU",
        fontsize=11,
    )

    fig.tight_layout()
    fig.savefig(OUT_PATH, dpi=130)
    print(f"Diagramme sauvegarde : {OUT_PATH}")


if __name__ == "__main__":
    main()
