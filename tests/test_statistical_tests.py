"""Tests des outils STATISTIQUES (Tache 5, Partie A) : intervalle de confiance par bootstrap
et test de Wilcoxon, utilises pour savoir si une difference de performance entre deux modeles
est "vraiment" significative ou juste du bruit aleatoire.
"""

from __future__ import annotations

import numpy as np

from src.evaluation.statistical_tests import bootstrap_metric_ci, compute_rmse, wilcoxon_paired_scores


def test_bootstrap_ci_contains_point_estimate_and_is_ordered():
    """Le "bootstrap" consiste a re-tirer au hasard (avec remise) plusieurs echantillons a
    partir des memes donnees, pour estimer a quel point une mesure (ici le RMSE) pourrait
    varier. L'intervalle de confiance (IC) obtenu doit toujours contenir l'estimation
    ponctuelle, et sa borne basse doit etre <= borne haute."""
    rng = np.random.default_rng(0)  # generateur aleatoire avec graine fixee : reproductible
    targets = rng.normal(150, 20, size=50)
    preds = targets + rng.normal(0, 5, size=50)  # predictions = vraie valeur + un peu de bruit

    result = bootstrap_metric_ci(preds, targets, metric_fn=compute_rmse, n_boot=500, seed=1)

    assert result["ci_lower"] <= result["point_estimate"] <= result["ci_upper"]
    assert result["n_test"] == 50
    assert result["confidence_level"] == 0.95  # IC a 95%, demande par l'enonce Tache 5


def test_bootstrap_ci_narrows_with_more_test_samples():
    """Plus on a d'exemples de test, plus l'estimation est precise : l'intervalle de
    confiance doit donc etre plus etroit avec 500 exemples qu'avec seulement 10."""
    rng = np.random.default_rng(0)

    def make_result(n):
        targets = rng.normal(150, 20, size=n)
        preds = targets + rng.normal(0, 5, size=n)
        return bootstrap_metric_ci(preds, targets, metric_fn=compute_rmse, n_boot=800, seed=2)

    small = make_result(10)
    large = make_result(500)
    width_small = small["ci_upper"] - small["ci_lower"]
    width_large = large["ci_upper"] - large["ci_lower"]

    assert width_large < width_small


def test_wilcoxon_identical_scores_not_significant():
    """Le test de Wilcoxon compare deux series de scores appariees (ex. meme graine, deux
    modeles differents). Si les deux series sont IDENTIQUES, il n'y a evidemment aucune
    difference significative (p_value = 1.0, la plus haute valeur possible = "aucune preuve
    de difference")."""
    scores = [10.0, 11.0, 9.5, 10.5, 10.2]
    result = wilcoxon_paired_scores(scores, scores, "a", "b")

    assert result["significatif_5pct"] is False
    assert result["p_value"] == 1.0


def test_wilcoxon_requires_same_length():
    """Le test de Wilcoxon est "apparie" : il compare score par score (meme graine des deux
    cotes), donc les deux listes doivent avoir la meme longueur, sinon c'est une erreur
    d'utilisation a signaler clairement plutot que de planter avec un message obscur."""
    import pytest

    with pytest.raises(ValueError):
        wilcoxon_paired_scores([1.0, 2.0], [1.0], "a", "b")
