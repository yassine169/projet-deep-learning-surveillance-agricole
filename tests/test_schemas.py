"""Tests de schema (types, plages de valeurs) - Pandera."""
from __future__ import annotations

import pandas as pd
import pytest
from pandera.errors import SchemaErrors

from src.validation.schemas import build_ndvi_schema, build_weather_schema, build_yield_raw_schema


def test_yield_raw_schema_valid(df_yield_raw, params):
    build_yield_raw_schema(params).validate(df_yield_raw, lazy=True)  # ne doit pas lever


def test_weather_schema_valid(df_weather, params):
    build_weather_schema(params).validate(df_weather, lazy=True)


def test_ndvi_schema_valid(df_ndvi, params):
    build_ndvi_schema(params).validate(df_ndvi, lazy=True)


def test_weather_schema_rejects_aberrant_temperature(df_weather, params):
    """Le controle qualite doit reellement detecter une valeur hors plage, pas juste passer."""
    df_bad = df_weather.copy()
    df_bad.loc[0, "avg_temp_nasa"] = 999.0
    with pytest.raises(SchemaErrors):
        build_weather_schema(params).validate(df_bad, lazy=True)


def test_ndvi_schema_rejects_out_of_range_value(df_ndvi, params):
    df_bad = df_ndvi.copy()
    df_bad.loc[0, "ndvi_mean"] = 5.0  # hors de [-1, 1]
    with pytest.raises(SchemaErrors):
        build_ndvi_schema(params).validate(df_bad, lazy=True)


def test_weather_schema_rejects_unknown_country(df_weather, params):
    df_bad = df_weather.copy()
    df_bad.loc[0, "country"] = "Pays Imaginaire"
    with pytest.raises(SchemaErrors):
        build_weather_schema(params).validate(df_bad, lazy=True)
