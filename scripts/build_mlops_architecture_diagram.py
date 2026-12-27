"""Script qui dessine (avec matplotlib) le schema complet de l'architecture MLOps (Tache 6).

Montre tout le cycle de vie : collecte des donnees -> pipeline DataOps -> entrainement ->
suivi MLflow -> registre de modeles -> API de service -> monitoring -> detection de derive
-> boucle de reentrainement. Sauvegarde en PNG.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # mode "sans ecran" : on dessine directement dans un fichier, pas une fenetre
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

OUT_PATH = "docs/figures/architecture_mlops_complete.png"


def box(ax, xy, w, h, text, color="#d8e2dc", fontsize=8, edgecolor="#1b4332"):
    """Dessine un rectangle arrondi avec du texte dedans (un "bloc" du schema)."""
    rect = mpatches.FancyBboxPatch(
        xy, w, h, boxstyle="round,pad=0.02,rounding_size=0.04",
        linewidth=1.3, edgecolor=edgecolor, facecolor=color,
    )
    ax.add_patch(rect)
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=fontsize)


def arrow(ax, start, end, color="#1b4332", style="-|>"):
    """Dessine une fleche entre deux points (pour montrer le sens du flux de donnees)."""
    ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle=style, color=color, lw=1.3))


def main() -> None:
    """Place tous les blocs et fleches du schema MLOps complet, puis sauvegarde l'image."""
    fig, ax = plt.subplots(figsize=(13, 8))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 8)
    ax.axis("off")

    # Rangee 1 : collecte
    box(ax, (0.2, 6.7), 2.1, 0.9, "Collecte\nUSDA NASS / NASA POWER /\nGoogle Earth Engine", color="#fde8d7")

    # Rangee 1->2 : DataOps
    box(ax, (3.0, 6.7), 2.3, 0.9, "DataOps (Tache 3)\ndvc repro : valide, nettoie,\naligne, decoupe par comte", color="#f6d6d6")

    # Entrainement
    box(ax, (6.0, 6.7), 2.3, 0.9, "Entrainement (Tache 4-5)\ntrain.py (5 graines) + Optuna\n(Tache 5, Partie B)", color="#d7e8fd")

    # MLflow tracking
    box(ax, (9.0, 6.7), 2.3, 0.9, "Suivi MLflow\n(experiences, metriques,\nartefacts, hash git/dvc)", color="#d7e8fd")

    # Registre
    box(ax, (9.0, 5.1), 2.3, 1.0, "Registre de modeles MLflow\nalias \"production\"\n(model_selection.py, Tache 5F)", color="#cdeac0")

    # API
    box(ax, (9.0, 3.4), 2.3, 1.0, "API FastAPI (Tache 6, B)\n/predict /explain /health\n/model-info /metrics", color="#ffe0a3")

    # Docker
    box(ax, (6.0, 3.4), 2.3, 1.0, "Conteneurs Docker\n(Tache 6, C)\napi + mlflow-ui + demo", color="#ffe0a3")

    # Demo
    box(ax, (3.0, 3.4), 2.1, 1.0, "Demo Streamlit\n(app/demo_predict.py)", color="#ffe0a3")

    # Monitoring
    box(ax, (9.0, 1.7), 2.3, 1.0, "Monitoring technique\n(Tache 6, D.1)\nPrometheus + Grafana", color="#e5d4ef")

    # Drift
    box(ax, (6.0, 1.7), 2.3, 1.0, "Detection de derive\n(Tache 6, D.2-D.3)\ndrift_scenario.py (KS test)", color="#e5d4ef")

    # Retrain loop
    box(ax, (3.0, 1.7), 2.3, 1.0, "Reentrainement\nchampion/challenger\n(retrain_loop.py)", color="#e5d4ef")

    # alerte -> boucle retour
    box(ax, (0.2, 1.7), 2.3, 1.0, "Alerte derive\n(seuil KS depasse)", color="#f6d6d6")

    # Fleches rangee superieure
    arrow(ax, (2.3, 7.15), (3.0, 7.15))
    arrow(ax, (5.3, 7.15), (6.0, 7.15))
    arrow(ax, (8.3, 7.15), (9.0, 7.15))

    # MLflow tracking -> registre
    arrow(ax, (10.15, 6.7), (10.15, 6.1))

    # Registre -> API
    arrow(ax, (10.15, 5.1), (10.15, 4.4))

    # API <-> Docker <-> Demo
    arrow(ax, (9.0, 3.9), (8.3, 3.9))
    arrow(ax, (6.0, 3.9), (5.1, 3.9))

    # API -> Monitoring
    arrow(ax, (10.15, 3.4), (10.15, 2.7))

    # Monitoring -> Drift
    arrow(ax, (9.0, 2.2), (8.3, 2.2))

    # Drift -> Alerte
    arrow(ax, (6.0, 2.2), (5.3, 2.2))
    arrow(ax, (3.0, 2.2), (2.5, 2.2))

    # Alerte/Drift -> Reentrainement (boucle retour)
    arrow(ax, (4.15, 1.7), (4.15, 1.0), style="-|>")
    ax.annotate(
        "si amelioration > marge justifiee :\nnouvelle version + alias \"production\" deplace",
        xy=(3.2, 0.75), fontsize=7.5, style="italic", color="#444",
    )
    arrow(ax, (4.15, 0.55), (10.15, 0.55), style="-|>", color="#6a4c93")
    arrow(ax, (10.15, 0.55), (10.15, 5.1), style="-|>", color="#6a4c93")

    ax.annotate(
        "Boucle complete : la detection de derive declenche un reentrainement champion/\n"
        "challenger ; une promotion reussie deplace l'alias MLflow consomme par l'API,\n"
        "sans redeployer de code (Tache 6, Partie D.3).",
        xy=(0.2, 0.15), fontsize=8.5, style="italic", color="#444",
    )

    ax.set_title(
        "Architecture MLOps complete (Tache 6, Partie E)\n"
        "Collecte -> DataOps -> Entrainement -> Registre -> API -> Monitoring -> Reentrainement",
        fontsize=12,
    )

    fig.tight_layout()
    fig.savefig(OUT_PATH, dpi=130)
    print(f"Diagramme sauvegarde : {OUT_PATH}")


if __name__ == "__main__":
    main()
