from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import load_params

FIPS_DTYPE = {"fips": str}


@pytest.fixture(scope="session")
def params():
    return load_params("configs/params.yaml")


@pytest.fixture(scope="session")
def df_yield_raw(params):
    return pd.read_csv(params["paths"]["yield_csv"], dtype=FIPS_DTYPE)


@pytest.fixture(scope="session")
def df_weather(params):
    return pd.read_csv(params["paths"]["weather_csv"])


@pytest.fixture(scope="session")
def df_ndvi(params):
    return pd.read_csv(params["paths"]["ndvi_csv"], dtype=FIPS_DTYPE)


@pytest.fixture(scope="session")
def df_yield_clean(params):
    return pd.read_csv(Path(params["paths"]["interim_dir"]) / "yield_clean.csv", dtype=FIPS_DTYPE)


@pytest.fixture(scope="session")
def df_merged(params):
    return pd.read_csv(Path(params["paths"]["merged_csv"]), dtype=FIPS_DTYPE)


@pytest.fixture(scope="session")
def df_train(params):
    return pd.read_csv(params["paths"]["train_csv"], dtype=FIPS_DTYPE)


@pytest.fixture(scope="session")
def df_val(params):
    return pd.read_csv(params["paths"]["val_csv"], dtype=FIPS_DTYPE)


@pytest.fixture(scope="session")
def df_test(params):
    return pd.read_csv(params["paths"]["test_csv"], dtype=FIPS_DTYPE)
