from __future__ import annotations

import pandas as pd
import pytest
import torch

from src.fusion.fusion_module import NDVI_COLUMNS, WEATHER_COLUMNS, FusionModule, build_batch_from_dataframe


@pytest.fixture
def real_batch(params):
    df_train = pd.read_csv(params["paths"]["train_csv"], dtype={"fips": str})
    counties = sorted(df_train["fips"].unique())
    fips_to_idx = {c: i for i, c in enumerate(counties)}

    batch_df = df_train.head(16)
    batch = build_batch_from_dataframe(batch_df, fips_to_idx)
    return batch, len(counties)


def test_forward_pass_shape_on_real_batch(real_batch):
    batch, n_counties = real_batch
    model = FusionModule(
        n_counties=n_counties,
        n_weather_features=len(WEATHER_COLUMNS),
        n_ndvi_features=batch["x_ndvi"].shape[1],
    )
    model.eval()
    with torch.no_grad():
        y_hat = model(batch["county_idx"], batch["x_weather"], batch["x_ndvi"])
    assert y_hat.shape == (batch["county_idx"].shape[0],)


def test_forward_pass_has_no_nan(real_batch):
    batch, n_counties = real_batch
    model = FusionModule(
        n_counties=n_counties,
        n_weather_features=len(WEATHER_COLUMNS),
        n_ndvi_features=batch["x_ndvi"].shape[1],
    )
    model.eval()
    with torch.no_grad():
        y_hat = model(batch["county_idx"], batch["x_weather"], batch["x_ndvi"])
    assert not torch.isnan(y_hat).any()
    assert not torch.isinf(y_hat).any()


def test_missing_modality_mask_changes_output(real_batch):
    batch, n_counties = real_batch
    model = FusionModule(
        n_counties=n_counties,
        n_weather_features=len(WEATHER_COLUMNS),
        n_ndvi_features=batch["x_ndvi"].shape[1],
    )
    model.eval()

    batch_size = batch["county_idx"].shape[0]
    mask_present = torch.ones(batch_size, 1)
    mask_absent = torch.zeros(batch_size, 1)

    with torch.no_grad():
        y_present = model(
            batch["county_idx"], batch["x_weather"], batch["x_ndvi"],
            mask_weather=mask_present, mask_ndvi=mask_present,
        )
        y_absent = model(
            batch["county_idx"], batch["x_weather"], batch["x_ndvi"],
            mask_weather=mask_present, mask_ndvi=mask_absent,
        )
    assert not torch.equal(y_present, y_absent), "Le masque NDVI=0 devrait changer la prediction."
    assert not torch.isnan(y_absent).any(), "Masquer une modalite ne doit jamais produire de NaN."


def test_batch_builder_matches_expected_columns(params):
    df_train = pd.read_csv(params["paths"]["train_csv"], dtype={"fips": str})
    ndvi_cols_present = [c for c in NDVI_COLUMNS if c in df_train.columns]
    assert ndvi_cols_present, "Aucune colonne NDVI mensuelle attendue n'est presente dans train.csv"
    for col in WEATHER_COLUMNS + ["fips", "yield_bu_ac"]:
        assert col in df_train.columns, f"Colonne attendue absente de train.csv : {col}"
