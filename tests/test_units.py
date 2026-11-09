"""Tests unitaires de fonctions isolees (pas d'appel reseau)."""
from __future__ import annotations

import pandas as pd
import pytest

from src.ingestion.ingest_ndvi import _stable_seed, simulate_ndvi
from src.ingestion.ingest_weather import aggregate_weather_values
from src.preprocessing.clean_yield import clean_yield


def test_aggregate_weather_values_filters_missing_sentinel():
    temp_by_day = {"20080101": 10.0, "20080102": -999, "20080103": 12.0}
    rain_by_day = {"20080101": 1.0, "20080102": 2.0, "20080103": -999}

    result = aggregate_weather_values(temp_by_day, rain_by_day, missing_value=-999)

    assert result["avg_temp_nasa"] == pytest.approx((10.0 + 12.0) / 2)
    assert result["rainfall_mm_nasa"] == pytest.approx(1.0 + 2.0)
    assert result["n_missing_days_temp"] == 1
    assert result["n_missing_days_rain"] == 1


def test_aggregate_weather_values_raises_if_all_missing():
    temp_by_day = {"20080101": -999}
    rain_by_day = {"20080101": 5.0}
    with pytest.raises(ValueError):
        aggregate_weather_values(temp_by_day, rain_by_day, missing_value=-999)


def test_stable_ndvi_seed_is_deterministic_and_order_independent():
    seed_a = _stable_seed(42, "Tunisia", 2008)
    seed_b = _stable_seed(42, "Tunisia", 2008)
    seed_c = _stable_seed(42, "France", 2008)
    assert seed_a == seed_b
    assert seed_a != seed_c


def test_simulate_ndvi_value_independent_of_other_countries_present(params):
    import logging

    logger = logging.getLogger("test")

    params_full = dict(params)
    params_full["countries"] = {"Tunisia": [33.9, 9.5], "France": [46.6, 2.2]}
    params_full["years"] = {"full": [2008], "sample": [2008]}
    params_full["sample"] = False

    params_alone = dict(params_full)
    params_alone["countries"] = {"Tunisia": [33.9, 9.5]}

    value_with_france = simulate_ndvi(params_full, logger)
    value_alone = simulate_ndvi(params_alone, logger)

    tunisia_full = value_with_france[value_with_france["country"] == "Tunisia"]["ndvi_mean"].iloc[0]
    tunisia_alone = value_alone[value_alone["country"] == "Tunisia"]["ndvi_mean"].iloc[0]
    assert tunisia_full == tunisia_alone


def test_clean_yield_removes_exact_duplicates(params):
    import logging

    logger = logging.getLogger("test")
    df = pd.DataFrame(
        {
            "Area": ["France", "France", "France"],
            "Item": ["Wheat", "Wheat", "Wheat"],
            "Year": [2008, 2008, 2008],
            "hg/ha_yield": [30000, 30000, 30000],
            "average_rain_fall_mm_per_year": [800.0, 800.0, 800.0],
            "pesticides_tonnes": [100.0, 100.0, 100.0],
            "avg_temp": [12.0, 12.0, 12.0],
        }
    )
    cleaned, _stats = clean_yield(df, params, logger)
    assert len(cleaned) == 1


def test_clean_yield_filters_unconfigured_countries(params):
    import logging

    logger = logging.getLogger("test")
    df = pd.DataFrame(
        {
            "Area": ["France", "Pays Non Configure"],
            "Item": ["Wheat", "Wheat"],
            "Year": [2008, 2008],
            "hg/ha_yield": [30000, 10000],
            "average_rain_fall_mm_per_year": [800.0, 500.0],
            "pesticides_tonnes": [100.0, 50.0],
            "avg_temp": [12.0, 20.0],
        }
    )
    cleaned, _stats = clean_yield(df, params, logger)
    assert "Pays Non Configure" not in cleaned["country"].values
    assert "France" in cleaned["country"].values
