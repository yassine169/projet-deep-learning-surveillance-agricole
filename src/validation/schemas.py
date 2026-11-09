"""Schemas Pandera pour chaque modalite brute. Toutes les plages viennent de
configs/params.yaml: quality_thresholds (aucun seuil code en dur).
"""
from __future__ import annotations

import pandera.pandas as pa
from pandera.pandas import Check, Column


def build_yield_raw_schema(params: dict) -> pa.DataFrameSchema:
    thr = params["quality_thresholds"]
    return pa.DataFrameSchema(
        {
            "Area": Column(str, nullable=False),
            "Item": Column(str, nullable=False),
            "Year": Column(int, Check.in_range(1900, 2100), nullable=False),
            "hg/ha_yield": Column(
                int, Check.in_range(thr["yield_min"], thr["yield_max"]), nullable=False
            ),
            "average_rain_fall_mm_per_year": Column(
                float, Check.in_range(thr["rainfall_min_mm"], thr["rainfall_max_mm"]), nullable=True
            ),
            "pesticides_tonnes": Column(float, Check.ge(0), nullable=True),
            "avg_temp": Column(
                float, Check.in_range(thr["temp_min_c"], thr["temp_max_c"]), nullable=True
            ),
        },
        strict=False,  # d'autres colonnes (ex. "Unnamed: 0") peuvent exister, non bloquant
        coerce=True,
    )


def build_weather_schema(params: dict) -> pa.DataFrameSchema:
    thr = params["quality_thresholds"]
    valid_countries = list(params["countries"].keys())
    return pa.DataFrameSchema(
        {
            "country": Column(str, Check.isin(valid_countries), nullable=False),
            "year": Column(int, Check.in_range(1900, 2100), nullable=False),
            "avg_temp_nasa": Column(
                float, Check.in_range(thr["temp_min_c"], thr["temp_max_c"]), nullable=False
            ),
            "rainfall_mm_nasa": Column(
                float, Check.in_range(thr["rainfall_min_mm"], thr["rainfall_max_mm"]), nullable=False
            ),
        },
        strict=False,
        coerce=True,
    )


def build_ndvi_schema(params: dict) -> pa.DataFrameSchema:
    thr = params["quality_thresholds"]
    valid_countries = list(params["countries"].keys())
    return pa.DataFrameSchema(
        {
            "country": Column(str, Check.isin(valid_countries), nullable=False),
            "year": Column(int, Check.in_range(1900, 2100), nullable=False),
            "ndvi_mean": Column(
                float, Check.in_range(thr["ndvi_min"], thr["ndvi_max"]), nullable=False
            ),
        },
        strict=False,
        coerce=True,
    )
