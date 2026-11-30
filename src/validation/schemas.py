from __future__ import annotations

import pandera.pandas as pa
from pandera.pandas import Check, Column


def build_yield_raw_schema(params: dict) -> pa.DataFrameSchema:
    thr = params["quality_thresholds"]
    return pa.DataFrameSchema(
        {
            "fips": Column(str, Check.str_length(5, 5), nullable=False),
            "year": Column(int, Check.in_range(1900, 2100), nullable=False),
            "yield_bu_ac": Column(
                float, Check.in_range(thr["yield_min"], thr["yield_max"]), nullable=False
            ),
        },
        strict=False,
        coerce=True,
    )


def build_weather_schema(params: dict) -> pa.DataFrameSchema:
    thr = params["quality_thresholds"]
    return pa.DataFrameSchema(
        {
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
    months = params["ndvi"]["months"]
    columns = {
        "fips": Column(str, Check.str_length(5, 5), nullable=False),
        "year": Column(int, Check.in_range(1900, 2100), nullable=False),
    }
    for month in months:
        columns[f"ndvi_{month:02d}"] = Column(
            float, Check.in_range(thr["ndvi_min"], thr["ndvi_max"]), nullable=True
        )
    return pa.DataFrameSchema(columns, strict=False, coerce=True)
