"""Script qui dessine (avec matplotlib) un schema de l'architecture de fusion FiLM+GMU.

C'est juste un dessin automatique : on place des rectangles ("box") relies par des
fleches pour montrer visuellement comment les 3 modalites (comte, meteo, NDVI) sont
transformees puis fusionnees avant la prediction finale. Le resultat est enregistre
en image PNG dans docs/figures/.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # mode "sans ecran" : on dessine directement dans un fichier, pas une fenetre
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

OUT_PATH = "docs/figures/architecture_fusion.png"


def box(ax, xy, w, h, text, color="#d8e2dc", fontsize=9, edgecolor="#1b4332"):
    """Dessine un rectangle arrondi avec du texte dedans (un "bloc" du schema)."""
    rect = mpatches.FancyBboxPatch(
        xy, w, h, boxstyle="round,pad=0.02,rounding_size=0.05",
        linewidth=1.4, edgecolor=edgecolor, facecolor=color,
    )
    ax.add_patch(rect)
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=fontsize, wrap=True)


def arrow(ax, start, end, color="#1b4332"):
    """Dessine une fleche entre deux points (pour relier deux blocs du schema)."""
    ax.annotate(
        "", xy=end, xytext=start,
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4, shrinkA=2, shrinkB=2),
    )


def main() -> None:
    """Place tous les blocs et fleches du schema, puis sauvegarde l'image finale."""
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 7)
    ax.axis("off")

    # Colonne 1 : les 3 modalites d'entree brutes
    box(ax, (0.3, 4.9), 2.0, 1.5, "Comte (fips)\n(categoriel, ~99 valeurs,\nIowa)", color="#fde8d7")
    box(ax, (0.3, 2.6), 2.4, 1.4, "Meteo (continu)\navg_temp_nasa,\nrainfall_mm_nasa", color="#d7e8fd")
    box(ax, (0.3, 0.9), 2.4, 1.2, "NDVI (continu)\nndvi_04..ndvi_10\n(7 valeurs mensuelles,\nreel : Earth Engine/Sentinel-2)", color="#d7e8fd")

    # Colonne 2 : un petit encodeur par modalite (transforme la donnee brute en vecteur appris)
    box(ax, (3.3, 4.9), 1.9, 1.5, "Embedding\ncomte (d=8)", color="#b7d6c2")
    box(ax, (3.3, 2.6), 2.1, 1.4, "Encodeur meteo\nMLP dense\n(2 -> 16 -> 16)", color="#b7d6c2")
    box(ax, (3.3, 0.9), 2.1, 1.2, "Encodeur NDVI\nMLP dense\n(7 -> 16)", color="#b7d6c2")

    box(ax, (3.3, 2.0), 2.1, 0.45, "masque_meteo (0/1)", color="#f6d6d6", fontsize=7.5)
    box(ax, (3.3, 0.5), 2.1, 0.3, "masque_ndvi (0/1)", color="#f6d6d6", fontsize=7.5)

    # Colonne 3 : le module de fusion (le comte "module" la meteo/NDVI via FiLM, puis une porte GMU pondere)
    box(ax, (6.3, 3.2), 2.3, 1.5, "Module de fusion\nFiLM(comte -> gamma,beta)\n+ GMU (porte apprise)\nsur [h_meteo ; h_ndvi]", color="#cdeac0")

    # Colonne 4 : la tete finale qui sort une seule valeur = la prediction de rendement
    box(ax, (9.1, 3.4), 1.6, 1.0, "Tete MLP\n(dense -> 1)", color="#ffe0a3")
    box(ax, (9.1, 5.0), 1.6, 0.8, "y_hat\n(rendement, bu/acre)", color="#ffd166", edgecolor="#b3261e")

    arrow(ax, (2.3, 5.6), (3.3, 5.6))
    arrow(ax, (2.7, 3.3), (3.3, 3.3))
    arrow(ax, (2.7, 1.5), (3.3, 1.5))

    arrow(ax, (5.2, 5.6), (6.3, 4.3))
    arrow(ax, (5.4, 3.3), (6.3, 3.9))
    arrow(ax, (5.4, 1.5), (6.3, 3.5))

    arrow(ax, (8.6, 3.9), (9.1, 3.9))
    arrow(ax, (9.9, 4.4), (9.9, 5.0))

    ax.set_title(
        "Architecture de fusion intermediaire retenue (Partie B.3)\n"
        "Encodeurs legers par modalite + FiLM (le comte conditionne la meteo/NDVI) + porte GMU",
        fontsize=11,
    )

    fig.tight_layout()
    fig.savefig(OUT_PATH, dpi=130)  # enregistre l'image sur le disque
    print(f"Diagramme sauvegarde : {OUT_PATH}")


if __name__ == "__main__":
    main()
