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
    model_cfg = load_model_config(MODEL_CONFIG_PATH)
    train_df = pd.read_csv(params["paths"]["train_csv"], dtype={"fips": str})
    county_vocab = build_county_vocab(train_df)
    norm_stats_path = Path(params["paths"]["processed_dir"]) / "normalization_stats.json"
    ds = MultimodalDataset(params["paths"]["train_csv"], norm_stats_path, county_vocab, model_cfg["modalities"])
    return ds, model_cfg, county_vocab


def test_forward_pass_shape_on_real_dataloader_batch(params):
    ds, model_cfg, vocab = _build_dataset(params)
    loader = DataLoader(ds, batch_size=16, shuffle=False, collate_fn=collate_fn)
    batch = next(iter(loader))

    model = MultimodalModel(model_cfg, len(vocab))
    model.eval()
    with torch.no_grad():
        preds = model(batch["inputs"], batch["mask"])

    assert preds.shape == (batch["y"].shape[0],)
    assert not torch.isnan(preds).any()


def test_missing_modality_forward_pass_works(params):
    ds, model_cfg, vocab = _build_dataset(params)
    loader = DataLoader(ds, batch_size=16, shuffle=False, collate_fn=collate_fn)
    batch = next(iter(loader))

    model = MultimodalModel(model_cfg, len(vocab))
    model.eval()

    mask_ndvi_absent = dict(batch["mask"])
    mask_ndvi_absent["ndvi"] = torch.zeros_like(mask_ndvi_absent["ndvi"])

    with torch.no_grad():
        preds_present = model(batch["inputs"], batch["mask"])
        preds_absent = model(batch["inputs"], mask_ndvi_absent)

    assert preds_absent.shape == preds_present.shape
    assert not torch.isnan(preds_absent).any()
    assert not torch.equal(preds_present, preds_absent), "Masquer le NDVI devrait changer la prediction."


def test_model_can_overfit_a_single_batch(params):
    ds, model_cfg, vocab = _build_dataset(params)
    set_seed(42)
    loader = DataLoader(ds, batch_size=16, shuffle=False, collate_fn=collate_fn)
    batch = next(iter(loader))

    model = MultimodalModel(model_cfg, len(vocab))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = torch.nn.MSELoss()

    initial_loss = None
    final_loss = None
    for step in range(200):
        optimizer.zero_grad()
        preds = model(batch["inputs"], batch["mask"])
        loss = loss_fn(preds, batch["y"])
        loss.backward()
        optimizer.step()
        if step == 0:
            initial_loss = loss.item()
        final_loss = loss.item()

    assert final_loss < initial_loss * 0.1, (
        f"Le modele devrait pouvoir sur-apprendre un seul batch (perte initiale={initial_loss:.2f}, "
        f"finale={final_loss:.2f}) -- sinon il y a un bug d'implementation, pas juste un manque de donnees."
    )


def test_reproducibility_same_seed_same_result(params):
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
