"""Tests UNITAIRES DU MODELE de fusion (Tache 4, Partie C.3) : les 4 tests minimums demandes
par l'enonce -- dimensions, modalite manquante, sur-apprentissage d'un batch, reproductibilite.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.common.seeding import set_seed
from src.data.dataset import MultimodalDataset, build_county_vocab, collate_fn
from src.models.multimodal import MultimodalModel, load_model_config

MODEL_CONFIG_PATH = "configs/models/fusion_retenue.yaml"


def _build_dataset(params):
    """Fonction utilitaire (prefixee par "_" car privee a ce fichier) qui prepare un vrai
    Dataset PyTorch a partir des donnees d'entrainement produites par le pipeline, pour que
    chaque test ci-dessous travaille sur un batch REEL (pas des donnees inventees)."""
    model_cfg = load_model_config(MODEL_CONFIG_PATH)
    train_df = pd.read_csv(params["paths"]["train_csv"], dtype={"fips": str})
    county_vocab = build_county_vocab(train_df)  # transforme chaque code FIPS en un entier
    norm_stats_path = Path(params["paths"]["processed_dir"]) / "normalization_stats.json"
    ds = MultimodalDataset(params["paths"]["train_csv"], norm_stats_path, county_vocab, model_cfg["modalities"])
    return ds, model_cfg, county_vocab


def test_forward_pass_shape_on_real_dataloader_batch(params):
    """Test de dimensions : la "passe avant" (forward pass, le calcul qui va des entrees a la
    prediction) doit renvoyer exactement une valeur de rendement par ligne du batch, et jamais
    de NaN (Not a Number, signe d'un bug numerique)."""
    ds, model_cfg, vocab = _build_dataset(params)
    loader = DataLoader(ds, batch_size=16, shuffle=False, collate_fn=collate_fn)
    batch = next(iter(loader))  # on prend juste le premier batch, pas besoin de tout parcourir

    model = MultimodalModel(model_cfg, len(vocab))
    model.eval()  # mode "evaluation" : desactive le dropout, pas d'apprentissage ici
    with torch.no_grad():  # pas besoin de calculer les gradients, on ne fait pas de backprop
        preds = model(batch["inputs"], batch["mask"])

    assert preds.shape == (batch["y"].shape[0],)  # une prediction par exemple du batch
    assert not torch.isnan(preds).any()


def test_missing_modality_forward_pass_works(params):
    """Test de modalite manquante : le modele doit quand meme pouvoir predire si on masque le
    NDVI (simulation d'un comte sans image satellite disponible, ex. a cause des nuages) --
    et la prediction doit logiquement changer par rapport au cas ou le NDVI est present."""
    ds, model_cfg, vocab = _build_dataset(params)
    loader = DataLoader(ds, batch_size=16, shuffle=False, collate_fn=collate_fn)
    batch = next(iter(loader))

    model = MultimodalModel(model_cfg, len(vocab))
    model.eval()

    # On fabrique un masque ou le NDVI est marque "absent" (0) pour toutes les lignes du batch.
    mask_ndvi_absent = dict(batch["mask"])
    mask_ndvi_absent["ndvi"] = torch.zeros_like(mask_ndvi_absent["ndvi"])

    with torch.no_grad():
        preds_present = model(batch["inputs"], batch["mask"])
        preds_absent = model(batch["inputs"], mask_ndvi_absent)

    assert preds_absent.shape == preds_present.shape
    assert not torch.isnan(preds_absent).any()
    assert not torch.equal(preds_present, preds_absent), "Masquer le NDVI devrait changer la prediction."


def test_model_can_overfit_a_single_batch(params):
    """Test de sur-apprentissage (sanity check classique en deep learning) : si on entraine le
    modele sur un seul petit batch pendant 200 iterations, la perte doit chuter fortement
    (diviser au moins par 10). Si ce n'est pas le cas, c'est le signe d'un BUG d'implementation
    (ex. gradients qui ne circulent pas), pas d'un manque de donnees -- un modele qui ne peut
    meme pas "apprendre par coeur" un seul batch a forcement un probleme de code."""
    ds, model_cfg, vocab = _build_dataset(params)
    set_seed(42)  # graine fixee : resultat reproductible d'une execution a l'autre
    loader = DataLoader(ds, batch_size=16, shuffle=False, collate_fn=collate_fn)
    batch = next(iter(loader))

    model = MultimodalModel(model_cfg, len(vocab))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = torch.nn.MSELoss()  # erreur quadratique moyenne : la perte classique en regression

    initial_loss = None
    final_loss = None
    for step in range(200):
        optimizer.zero_grad()  # remet les gradients a zero avant chaque nouvelle etape
        preds = model(batch["inputs"], batch["mask"])
        loss = loss_fn(preds, batch["y"])
        loss.backward()  # calcule les gradients (retropropagation)
        optimizer.step()  # met a jour les poids du modele dans la direction qui reduit la perte
        if step == 0:
            initial_loss = loss.item()
        final_loss = loss.item()

    assert final_loss < initial_loss * 0.1, (
        f"Le modele devrait pouvoir sur-apprendre un seul batch (perte initiale={initial_loss:.2f}, "
        f"finale={final_loss:.2f}) -- sinon il y a un bug d'implementation, pas juste un manque de donnees."
    )


def test_reproducibility_same_seed_same_result(params):
    """Test de reproductibilite : deux modeles crees avec la MEME graine aleatoire doivent
    produire exactement la meme prediction (meme initialisation des poids), alors qu'une graine
    DIFFERENTE doit donner une initialisation differente (sinon la graine ne sert a rien)."""
    ds, model_cfg, vocab = _build_dataset(params)
    loader = DataLoader(ds, batch_size=16, shuffle=False, collate_fn=collate_fn)
    batch = next(iter(loader))

    def _predict_with_seed(seed: int) -> torch.Tensor:
        set_seed(seed)
        model = MultimodalModel(model_cfg, len(vocab))
        model.eval()
        with torch.no_grad():
            return model(batch["inputs"], batch["mask"])

    preds_a = _predict_with_seed(123)
    preds_b = _predict_with_seed(123)
    preds_c = _predict_with_seed(999)

    assert torch.allclose(preds_a, preds_b), "Meme graine (CPU) devrait donner le meme resultat."
    assert not torch.allclose(preds_a, preds_c), "Une graine differente devrait donner une initialisation differente."
