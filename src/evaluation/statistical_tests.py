"""Petites fonctions statistiques reutilisees par plusieurs scripts de la Tache 5 :
calcul de metriques (RMSE, R2), intervalle de confiance par bootstrap, et test
statistique de Wilcoxon pour comparer deux modeles."""

from __future__ import annotations

import numpy as np
from scipy import stats


def compute_rmse(preds: np.ndarray, targets: np.ndarray) -> float:
    """RMSE (Root Mean Squared Error) : la racine carree de la moyenne des erreurs au
    carre. Plus c'est petit, mieux le modele predit. Meme unite que la cible (bu/acre)."""
    return float(np.sqrt(np.mean((preds - targets) ** 2)))


def compute_r2(preds: np.ndarray, targets: np.ndarray) -> float:
    """R2 (coefficient de determination) : proportion de la variance de la cible expliquee
    par le modele, entre 0 (pas mieux qu'une moyenne constante) et 1 (predictions
    parfaites). Peut etre negatif si le modele est pire qu'une simple moyenne."""
    ss_res = np.sum((targets - preds) ** 2)
    ss_tot = np.sum((targets - targets.mean()) ** 2)
    if ss_tot == 0:
        return float("nan")
    return float(1 - ss_res / ss_tot)


def bootstrap_metric_ci(
    preds: np.ndarray,
    targets: np.ndarray,
    metric_fn=compute_rmse,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict:
    """IC a (1-alpha) par bootstrap sur les echantillons de test (Tache 5, Partie A.2).

    Re-echantillonne les paires (pred, target) avec remise, recalcule la metrique a
    chaque tirage, et prend les percentiles empiriques comme bornes de l'IC.
    """
    rng = np.random.default_rng(seed)
    n = len(targets)
    point_estimate = metric_fn(preds, targets)
    boot_values = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_values[i] = metric_fn(preds[idx], targets[idx])
    lower = float(np.nanpercentile(boot_values, 100 * alpha / 2))
    upper = float(np.nanpercentile(boot_values, 100 * (1 - alpha / 2)))
    return {
        "point_estimate": round(point_estimate, 4),
        "ci_lower": round(lower, 4),
        "ci_upper": round(upper, 4),
        "confidence_level": 1 - alpha,
        "n_bootstrap": n_boot,
        "n_test": n,
    }


def wilcoxon_paired_scores(scores_a: list[float], scores_b: list[float], name_a: str, name_b: str) -> dict:
    """Test de Wilcoxon (signe-rang) apparie sur les scores par graine (Tache 5, Partie A.3).

    Les scores doivent venir des MEMES graines dans le meme ordre (comparaison appariee).
    Avec un petit nombre de graines (3-5), la puissance du test est volontairement signalee
    comme faible plutot que masquee -- voir le champ "limite_statistique".
    """
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    if len(a) != len(b):
        raise ValueError("scores_a et scores_b doivent avoir la meme longueur (graines appariees)")
    diffs = a - b
    result = {
        "comparaison": f"{name_a} vs {name_b}",
        "n_graines": len(a),
        "scores_a_mean": round(float(a.mean()), 4),
        "scores_b_mean": round(float(b.mean()), 4),
        "mean_diff": round(float(diffs.mean()), 4),
    }
    if np.allclose(diffs, 0):
        result.update({"statistic": None, "p_value": 1.0, "significatif_5pct": False})
    else:
        try:
            stat, p_value = stats.wilcoxon(a, b)
            result.update({"statistic": float(stat), "p_value": float(p_value), "significatif_5pct": bool(p_value < 0.05)})
        except ValueError as e:
            result.update({"statistic": None, "p_value": None, "significatif_5pct": None, "erreur": str(e)})
    result["limite_statistique"] = (
        f"n={len(a)} graines : test de Wilcoxon a tres faible puissance avec si peu "
        "d'observations appariees (le p le plus petit possible avec n=5 est deja > 0.05 pour "
        "un test bilateral standard) -- a interpreter comme un indice, pas une preuve, et toujours "
        "lu conjointement avec l'IC bootstrap et l'ecart par rapport aux ecarts-types combines."
    )
    return result
