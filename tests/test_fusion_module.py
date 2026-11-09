"""Tests du prototype PyTorch de fusion (bonus B.4) : formes, masque de
modalite absente, absence de NaN - sur un vrai batch issu du pipeline."""
from __future__ import annotations

import pandas as pd
import pytest
import torch

from src.fusion.fusion_module import (
    NDVI_COLUMNS,
    WEATHER_COLUMNS,
    FusionModule,
    build_batch_from_dataframe,
)


@pytest.fixture
def real_batch(params):
    df_train = pd.read_csv(params["paths"]["train_csv"])
    crops = sorted(df_train["crop"].unique())
    countries = sorted(df_train["country"].unique())
    crop_to_idx = {c: i for i, c in enumerate(crops)}
    country_to_idx = {c: i for i, c in enumerate(countries)}

    batch_df = df_train.head(16)
    batch = build_batch_from_dataframe(batch_df, crop_to_idx, country_to_idx)
    return batch, len(crops), len(countries)


def test_forward_pass_shape_on_real_batch(real_batch):
    batch, n_crops, n_countries = real_batch
    model = FusionModule(n_crops=n_crops, n_countries=n_countries, n_weather_features=len(WEATHER_COLUMNS))
    model.eval()
    with torch.no_grad():
        y_hat = model(batch["crop_idx"], batch["country_idx"], batch["x_weather"], batch["x_ndvi"])
    assert y_hat.shape == (16,)


def test_forward_pass_has_no_nan(real_batch):
    batch, n_crops, n_countries = real_batch
    model = FusionModule(n_crops=n_crops, n_countries=n_countries, n_weather_features=len(WEATHER_COLUMNS))
    model.eval()
    with torch.no_grad():
        y_hat = model(batch["crop_idx"], batch["country_idx"], batch["x_weather"], batch["x_ndvi"])
    assert not torch.isnan(y_hat).any()
    assert not torch.isinf(y_hat).any()


def test_missing_modality_mask_changes_output(real_batch):
    """Masquer le NDVI (modalite absente) doit changer la sortie, preuve que le
    masque est reellement pris en compte par le reseau (pas ignore)."""
    batch, n_crops, n_countries = real_batch
    model = FusionModule(n_crops=n_crops, n_countries=n_countries, n_weather_features=len(WEATHER_COLUMNS))
    model.eval()

    batch_size = batch["crop_idx"].shape[0]
    mask_present = torch.ones(batch_size, 1)
    mask_absent = torch.zeros(batch_size, 1)

    with torch.no_grad():
        y_present = model(
            batch["crop_idx"], batch["country_idx"], batch["x_weather"], batch["x_ndvi"],
            mask_weather=mask_present, mask_ndvi=mask_present,
        )
        y_absent = model(
            batch["crop_idx"], batch["country_idx"], batch["x_weather"], batch["x_ndvi"],
            mask_weather=mask_present, mask_ndvi=mask_absent,
        )
    # torch.allclose() serait trompeur ici : avec des poids aleatoires non
    # entraines, l'effet du masque peut etre numeriquement tres petit par
    # rapport a l'amplitude des sorties non entrainees, et tomber dans la
    # tolerance par defaut d'allclose meme si le masque a bien ete applique
    # (bug de test reel rencontre et corrige, voir docs/explications.md
    # etape 17). torch.equal() verifie une egalite exacte : la bonne
    # question ici est "le masque a-t-il eu UN effet", pas "un effet large".
    assert not torch.equal(y_present, y_absent), "Le masque NDVI=0 devrait changer la prediction."
    assert not torch.isnan(y_absent).any(), "Masquer une modalite ne doit jamais produire de NaN."


def test_batch_builder_matches_expected_columns(params):
    df_train = pd.read_csv(params["paths"]["train_csv"])
    for col in WEATHER_COLUMNS + NDVI_COLUMNS + ["crop", "country", "yield_hg_ha"]:
        assert col in df_train.columns, f"Colonne attendue absente de train.csv : {col}"
