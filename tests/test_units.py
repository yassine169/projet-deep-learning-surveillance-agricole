from __future__ import annotations

import pandas as pd
import pytest

from src.ingestion.ingest_ndvi import _stable_seed, simulate_ndvi
from src.ingestion.ingest_weather import aggregate_weather_values
from src.preprocessing.clean_yield import clean_yield


def test_aggregate_weather_values_filters_missing_sentinel():
    temp_by_day = {"20190101": 10.0, "20190102": -999, "20190103": 12.0}
    rain_by_day = {"20190101": 1.0, "20190102": 2.0, "20190103": -999}

    result = aggregate_weather_values(temp_by_day, rain_by_day, missing_value=-999)

    assert result["avg_temp_nasa"] == pytest.approx((10.0 + 12.0) / 2)
    assert result["rainfall_mm_nasa"] == pytest.approx(1.0 + 2.0)
    assert result["n_missing_days_temp"] == 1
    assert result["n_missing_days_rain"] == 1


def test_aggregate_weather_values_raises_if_all_missing():
    temp_by_day = {"20190101": -999}
    rain_by_day = {"20190101": 5.0}
    with pytest.raises(ValueError):
        aggregate_weather_values(temp_by_day, rain_by_day, missing_value=-999)


def test_stable_ndvi_seed_is_deterministic_and_order_independent():
    seed_a = _stable_seed(42, "19900", 2019, 7)
    seed_b = _stable_seed(42, "19900", 2019, 7)
    seed_c = _stable_seed(42, "19901", 2019, 7)
    assert seed_a == seed_b
    assert seed_a != seed_c


def test_simulate_ndvi_value_independent_of_other_fips_present(params):
    import logging

    logger = logging.getLogger("test")

    params_full = dict(params)
    params_full["region"] = dict(params["region"])
    params_full["region"]["fixture_fips"] = ["19900", "19901"]
    params_full["years"] = {"full": [2019], "sample": [2019]}
    params_full["sample"] = False

    params_alone = dict(params_full)
    params_alone["region"] = dict(params_full["region"])
    params_alone["region"]["fixture_fips"] = ["19900"]

    value_with_other = simulate_ndvi(params_full, logger)
    value_alone = simulate_ndvi(params_alone, logger)

    month_col = f"ndvi_{params['ndvi']['months'][0]:02d}"
    fips_full = value_with_other[value_with_other["fips"] == "19900"][month_col].iloc[0]
    fips_alone = value_alone[value_alone["fips"] == "19900"][month_col].iloc[0]
    assert fips_full == fips_alone


def test_clean_yield_removes_exact_duplicates(params):
    import logging

    logger = logging.getLogger("test")
    df = pd.DataFrame(
        {
            "fips": ["19900", "19900", "19900"],
            "county_name": ["Comte_test", "Comte_test", "Comte_test"],
            "year": [2019, 2019, 2019],
            "yield_bu_ac": [170.0, 170.0, 170.0],
        }
    )
    cleaned, _stats = clean_yield(df, params, logger)
    assert len(cleaned) == 1


def test_clean_yield_drops_rows_with_missing_values(params):
    import logging

    logger = logging.getLogger("test")
    df = pd.DataFrame(
        {
            "fips": ["19900", "19901"],
            "year": [2019, 2019],
            "yield_bu_ac": [170.0, None],
        }
    )
    cleaned, stats = clean_yield(df, params, logger)
    assert len(cleaned) == 1
    assert cleaned["fips"].iloc[0] == "19900"
    assert stats["n_in"] == 2
