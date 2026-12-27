"""Tache 5, Partie E : explicabilite -- essayer de comprendre POURQUOI le modele predit
ce qu'il predit, pas seulement MESURER sa performance.

Idee centrale : les "valeurs de Shapley" (empruntees a la theorie des jeux) permettent de
repartir equitablement la "contribution" de chaque modalite (comte, meteo, NDVI) a une
prediction, en comparant ce que donne le modele avec et sans chaque modalite, sur TOUTES
les combinaisons possibles (ici 2^3 = 8, puisqu'on a 3 modalites).

Ce script calcule aussi des tests pour verifier que ces explications sont dignes de
confiance (test de fidelite, sanity check par randomisation des poids) plutot que de les
prendre pour acquises.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import load_params
from src.common.logging_utils import get_logger
from src.data.dataset import NDVI_COLUMNS, WEATHER_COLUMNS, MultimodalDataset, collate_fn, load_county_vocab
from src.evaluation.statistical_tests import compute_rmse
from src.models.multimodal import MultimodalModel, load_model_config

STAGE = "explainability"
VARIANT = "fusion_retenue"
RNG_SEED = 42


def load_model_and_data(params: dict):
    """Recharge le modele final `fusion_retenue` deja entraine et prepare un seul grand
    batch avec TOUT l'ensemble de test (pratique pour pouvoir re-predire plein de fois
    avec des modalites masquees/permutees sans recharger les donnees a chaque fois)."""
    model_dir = Path("models") / VARIANT
    model_cfg = load_model_config(model_dir / "model_config.yaml")
    county_vocab = load_county_vocab(model_dir / "county_vocab.json")
    model = MultimodalModel(model_cfg, len(county_vocab))
    model.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu"))
    model.eval()

    norm_stats_path = Path(params["paths"]["processed_dir"]) / "normalization_stats.json"
    ds = MultimodalDataset(params["paths"]["test_csv"], norm_stats_path, county_vocab, model_cfg["modalities"])
    loader = DataLoader(ds, batch_size=len(ds), shuffle=False, collate_fn=collate_fn)
    batch = next(iter(loader))
    return model, model_cfg, batch


@torch.no_grad()
def predict_with_subset(model, batch, subset: set[str]) -> np.ndarray:
    """Refait une prediction en ne gardant actives que les modalites de `subset` (les
    autres sont masquees a zero, comme si elles etaient absentes) -- c'est la brique de
    base pour calculer les valeurs de Shapley : il faut pouvoir "simuler" n'importe quel
    sous-ensemble de modalites presentes."""
    mask = {m: (v if m in subset else torch.zeros_like(v)) for m, v in batch["mask"].items()}
    return model(batch["inputs"], mask).numpy()


def all_subsets(modalities: list[str]):
    """Genere tous les sous-ensembles possibles d'une liste de modalites, de l'ensemble
    vide (aucune modalite) a l'ensemble complet -- pour 3 modalites, ca fait 2^3 = 8
    sous-ensembles."""
    for r in range(len(modalities) + 1):
        yield from itertools.combinations(modalities, r)


def shapley_values_global(model, batch, modalities: list[str]) -> dict:
    """Shapley exact au niveau modalite, caracteristique = -RMSE global du test avec le
    sous-ensemble present (Tache 5, E.1). Calcul exact sur les 2^3=8 combinaisons."""
    targets = batch["y"].numpy()
    v = {}
    for subset in all_subsets(modalities):
        preds = predict_with_subset(model, batch, set(subset))
        v[frozenset(subset)] = -compute_rmse(preds, targets)

    n = len(modalities)
    shapley = {}
    for i in modalities:
        others = [m for m in modalities if m != i]
        total = 0.0
        for subset in all_subsets(others):
            s = frozenset(subset)
            s_with_i = frozenset(set(subset) | {i})
            weight = math.factorial(len(subset)) * math.factorial(n - len(subset) - 1) / math.factorial(n)
            total += weight * (v[s_with_i] - v[s])
        shapley[i] = total
    return {"characteristic_function": {",".join(sorted(k)) or "aucune": round(val, 4) for k, val in v.items()}, "shapley_values": {k: round(val, 4) for k, val in shapley.items()}}


def shapley_values_per_example(model, batch, modalities: list[str], example_idx: int) -> dict:
    """Shapley par exemple : caracteristique = prediction elle-meme (pas une metrique
    agregee), baseline = prediction quand aucune modalite n'est presente."""
    single_batch = {
        "inputs": {m: v[example_idx : example_idx + 1] for m, v in batch["inputs"].items()},
        "mask": {m: v[example_idx : example_idx + 1] for m, v in batch["mask"].items()},
    }
    v = {}
    for subset in all_subsets(modalities):
        pred = predict_with_subset(model, single_batch, set(subset))[0]
        v[frozenset(subset)] = float(pred)

    n = len(modalities)
    shapley = {}
    for i in modalities:
        others = [m for m in modalities if m != i]
        total = 0.0
        for subset in all_subsets(others):
            s = frozenset(subset)
            s_with_i = frozenset(set(subset) | {i})
            weight = math.factorial(len(subset)) * math.factorial(n - len(subset) - 1) / math.factorial(n)
            total += weight * (v[s_with_i] - v[s])
        shapley[i] = round(total, 4)

    baseline = v[frozenset()]
    full = v[frozenset(modalities)]
    sum_marginals = sum(v[frozenset({m})] - baseline for m in modalities)
    interaction_residual = (full - baseline) - sum_marginals
    return {
        "baseline_prediction": round(baseline, 4),
        "full_prediction": round(full, 4),
        "shapley_contributions": shapley,
        "emap_style_interaction_residual": round(interaction_residual, 4),
        "interpretation_interaction": (
            "residu non-nul => le modele exploite une vraie interaction entre modalites "
            "(pas une simple somme de contributions independantes), cf. EMAP Hessel & Lee 2020"
            if abs(interaction_residual) > 0.5
            else "residu proche de zero => proche d'une simple somme de contributions independantes"
        ),
    }


def permutation_importance_within_modality(model, batch, modality: str, feature_names: list[str], rng: np.random.Generator) -> dict:
    """Importance par permutation (Tache 5, E.2, tabulaire) : on melange UNE feature a la
    fois a l'interieur de la modalite, reste inchange, mesure la degradation de RMSE."""
    targets = batch["y"].numpy()
    with torch.no_grad():
        base_preds = model(batch["inputs"], batch["mask"]).numpy()
    base_rmse = compute_rmse(base_preds, targets)

    results = {}
    n = batch["inputs"][modality].shape[0]
    for feat_idx, feat_name in enumerate(feature_names):
        inputs = {k: v.clone() for k, v in batch["inputs"].items()}
        perm = torch.tensor(rng.permutation(n))
        inputs[modality][:, feat_idx] = inputs[modality][perm, feat_idx]
        with torch.no_grad():
            preds = model(inputs, batch["mask"]).numpy()
        rmse = compute_rmse(preds, targets)
        results[feat_name] = round(rmse - base_rmse, 4)
    return {"base_rmse": round(base_rmse, 4), "rmse_degradation_per_feature": results}


def gate_values_by_county(model, batch, county_vocab_inv: dict[int, str]) -> dict:
    """Recupere la valeur moyenne de la "porte" GMU (un nombre entre 0 et 1 qui dit combien
    le modele fait confiance a la meteo/au NDVI vs. au comte) pour chaque comte, afin de
    voir si certains comtes font plus confiance a une modalite qu'une autre."""
    with torch.no_grad():
        reps = {m: enc(batch["inputs"][m]) for m, enc in model.encoders.items()}
        _, gate = model.fusion.forward_with_gate(reps, batch["mask"])
    mean_gate_per_example = gate.mean(dim=-1).numpy()
    county_idx = batch["inputs"]["county"].numpy()
    per_county = {}
    for idx, g in zip(county_idx, mean_gate_per_example):
        fips = county_vocab_inv.get(int(idx), "inconnu")
        per_county.setdefault(fips, []).append(float(g))
    return {fips: round(float(np.mean(vals)), 4) for fips, vals in per_county.items()}


def fidelity_test(model, batch, modalities: list[str], shapley: dict, rng: np.random.Generator) -> dict:
    """Test de suppression (Tache 5, E.3) : retire les modalites dans l'ordre de leur
    importance Shapley (plus importante en premier) et compare a l'ordre aleatoire moyen --
    une bonne explication doit degrader la performance plus vite que l'ordre aleatoire."""
    targets = batch["y"].numpy()
    ranked = sorted(modalities, key=lambda m: -abs(shapley[m]))

    def degradation_curve(order: list[str]) -> list[float]:
        present = set(modalities)
        curve = []
        for m in order:
            present.discard(m)
            preds = predict_with_subset(model, batch, present)
            curve.append(compute_rmse(preds, targets))
        return curve

    importance_curve = degradation_curve(ranked)

    all_orders = list(itertools.permutations(modalities))
    random_curves = [degradation_curve(list(order)) for order in all_orders]
    mean_random_curve = np.mean(random_curves, axis=0).tolist()

    return {
        "removal_order_by_importance": ranked,
        "rmse_after_each_removal_importance_order": [round(v, 4) for v in importance_curve],
        "rmse_after_each_removal_mean_over_all_orders": [round(v, 4) for v in mean_random_curve],
        "area_under_curve_importance_order": round(float(np.trapezoid(importance_curve)), 4),
        "area_under_curve_mean_random": round(float(np.trapezoid(mean_random_curve)), 4),
        "interpretation": (
            "l'ordre par importance degrade la RMSE plus vite (aire sous la courbe plus grande) "
            "que la moyenne des ordres aleatoires => l'explication Shapley est fidele"
            if np.trapezoid(importance_curve) >= np.trapezoid(mean_random_curve)
            else "l'ordre par importance ne degrade pas plus vite que l'ordre aleatoire moyen "
            "=> a nuancer, peu de modalites rendent ce test peu discriminant"
        ),
    }


def sanity_check_randomized_weights(model_cfg: dict, county_vocab_size: int, batch, modalities: list[str], trained_shapley: dict) -> dict:
    """Sanity check par randomisation des poids (Adebayo et al. 2018, Tache 5 E.3) : un
    modele aux poids aleatoires (non entraine) doit donner des valeurs de Shapley
    DIFFERENTES du modele entraine -- sinon l'explication ne reflete rien d'appris."""
    random_model = MultimodalModel(model_cfg, county_vocab_size)
    random_model.eval()
    result = shapley_values_global(random_model, batch, modalities)
    random_shapley = result["shapley_values"]
    max_abs_diff = max(abs(trained_shapley[m] - random_shapley[m]) for m in modalities)
    return {
        "shapley_values_trained_model": trained_shapley,
        "shapley_values_random_weights": random_shapley,
        "max_abs_difference": round(max_abs_diff, 4),
        "verdict": (
            "PASS -- les valeurs de Shapley du modele entraine different nettement de celles "
            "d'un modele aux poids aleatoires : l'explication reflete bien quelque chose d'appris"
            if max_abs_diff > 0.5
            else "ECHEC -- les valeurs de Shapley sont proches de celles d'un modele aleatoire, "
            "l'explication pourrait n'etre qu'un artefact de l'architecture"
        ),
    }


def run(config_path: str = "configs/params.yaml") -> None:
    """Point d'entree de l'etape DVC `explain` : calcule toutes les explications (Shapley
    global et par exemple, importance par permutation, test de fidelite, sanity check),
    construit une "galerie" des meilleures/pires predictions commentees, et sauvegarde
    tout dans `reports/explainability_report.json` + des graphiques."""
    params = load_params(config_path)
    logger = get_logger(STAGE, params)
    reports_dir = Path(params["paths"]["reports_dir"])
    plots_dir = reports_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RNG_SEED)

    model, model_cfg, batch = load_model_and_data(params)
    modalities = model_cfg["modalities"]

    global_shapley = shapley_values_global(model, batch, modalities)
    logger.info("[E.1] Shapley global (modalites) : %s", global_shapley["shapley_values"])

    n_examples = batch["y"].shape[0]
    sample_idx = rng.choice(n_examples, size=min(10, n_examples), replace=False)
    per_example = [
        {"example_idx": int(i), **shapley_values_per_example(model, batch, modalities, int(i))}
        for i in sample_idx
    ]

    county_vocab = load_county_vocab(Path("models") / VARIANT / "county_vocab.json")
    county_vocab_inv = {v: k for k, v in county_vocab.items()}

    gates = {}
    gates_note = None
    if "county" in modalities:
        test_gates = gate_values_by_county(model, batch, county_vocab_inv)
        if len(test_gates) <= 1:
            # Le split par entite (Tache 3) rend TOUS les comtes de test "inconnus" par
            # construction -- la porte GMU par comte n'est donc analysable que sur le TRAIN,
            # ou les comtes reels existent (analyse descriptive de l'entrainement, pas du test).
            norm_stats_path = Path(params["paths"]["processed_dir"]) / "normalization_stats.json"
            train_ds = MultimodalDataset(params["paths"]["train_csv"], norm_stats_path, county_vocab, modalities)
            train_loader = DataLoader(train_ds, batch_size=len(train_ds), shuffle=False, collate_fn=collate_fn)
            train_batch = next(iter(train_loader))
            gates = gate_values_by_county(model, train_batch, county_vocab_inv)
            gates_note = (
                "Calcule sur le TRAIN (pas le test) : le split par entite (Tache 3) fait que "
                "100% des comtes de test sont 'inconnus' par construction (jamais vus a "
                "l'entrainement), donc la porte GMU par comte reel n'est observable que sur le "
                "train -- analyse descriptive de ce que le modele a appris, pas une evaluation."
            )
        else:
            gates = test_gates

    perm_importance = {}
    if "weather" in modalities:
        perm_importance["weather"] = permutation_importance_within_modality(model, batch, "weather", WEATHER_COLUMNS, rng)
    if "ndvi" in modalities:
        ndvi_cols_present = [c for c in NDVI_COLUMNS]
        perm_importance["ndvi"] = permutation_importance_within_modality(model, batch, "ndvi", ndvi_cols_present, rng)

    fidelity = fidelity_test(model, batch, modalities, global_shapley["shapley_values"], rng)
    sanity = sanity_check_randomized_weights(model_cfg, len(county_vocab), batch, modalities, global_shapley["shapley_values"])

    targets = batch["y"].numpy()
    with torch.no_grad():
        preds = model(batch["inputs"], batch["mask"]).numpy()
    residuals = np.abs(preds - targets)
    best_idx = np.argsort(residuals)[:5]
    worst_idx = np.argsort(residuals)[-5:]
    def gallery_entry(i: int) -> dict:
        return {
            "example_idx": int(i),
            "y_true": round(float(targets[i]), 2),
            "y_pred": round(float(preds[i]), 2),
            "shapley_contributions": shapley_values_per_example(model, batch, modalities, int(i))["shapley_contributions"],
        }

    gallery = {
        "best_predicted": [gallery_entry(i) for i in best_idx],
        "worst_predicted": [gallery_entry(i) for i in worst_idx],
    }

    output = {
        "variant": VARIANT,
        "modality_shapley_global": global_shapley,
        "modality_shapley_per_example_sample": per_example,
        "gate_values_mean_by_county": gates,
        "gate_values_note": gates_note,
        "permutation_importance_within_modality": perm_importance,
        "fidelity_test": fidelity,
        "sanity_check_randomized_weights": sanity,
        "gallery_best_worst_predictions": gallery,
        "note_methode": (
            "Nos 3 modalites sont toutes tabulaires (comte categoriel, meteo et NDVI continus) -- "
            "pas d'image/texte/audio dans ce projet, donc Grad-CAM/Integrated Gradients sur "
            "embeddings de texte ne s'appliquent pas. SHAP (librairie) a ete delibrement evite "
            "pour ne pas repeter le conflit de DLL Windows pyarrow/PyTorch deja rencontre avec "
            "mlflow complet (voir docs/rapport/rapport_tache4.md 5.3) -- l'importance par "
            "permutation (une des deux methodes explicitement suggerees par l'enonce pour le "
            "tabulaire) est utilisee a la place, et les valeurs de Shapley au niveau modalite "
            "sont calculees exactement a la main (pas besoin de la librairie SHAP pour 3 "
            "modalites, 8 combinaisons)."
        ),
    }

    out_path = reports_dir / "explainability_report.json"
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Rapport d'explicabilite ecrit : %s", out_path)

    plt.figure(figsize=(5, 3.5))
    names = list(global_shapley["shapley_values"].keys())
    values = list(global_shapley["shapley_values"].values())
    plt.barh(names, values, color="#1b4332")
    plt.xlabel("Valeur de Shapley (caracteristique = -RMSE test)")
    plt.title("Contribution de chaque modalite (fusion_retenue)")
    plt.tight_layout()
    plt.savefig(plots_dir / "shapley_modalities.png", dpi=110)
    plt.close()

    if gates:
        plt.figure(figsize=(7, 3.5))
        counties = list(gates.keys())
        plt.bar(counties, [gates[c] for c in counties], color="#52b788")
        plt.ylabel("Valeur moyenne de la porte GMU")
        plt.title("Porte GMU moyenne par comte de test")
        plt.xticks(rotation=45, ha="right", fontsize=7)
        plt.tight_layout()
        plt.savefig(plots_dir / "gmu_gate_by_county.png", dpi=110)
        plt.close()


if __name__ == "__main__":
    run()
