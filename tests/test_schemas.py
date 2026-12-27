"""Tests de SCHEMA ET TYPES ATTENDUS (Tache 3, A.2 point 5, 1ere categorie demandee).

Un "schema" (ici via la bibliotheque Pandera) decrit a l'avance ce a quoi des donnees valides
doivent ressembler : quelles colonnes existent, quel type (texte/nombre), quelle plage de
valeurs. On teste a la fois que les vraies donnees respectent le schema, ET que le schema
REJETTE bien une donnee invalide quand on en fabrique une exprès (sinon un schema qui ne
rejette jamais rien ne sert a rien).
"""

from __future__ import annotations

import pytest
from pandera.errors import SchemaErrors

from src.validation.schemas import build_ndvi_schema, build_weather_schema, build_yield_raw_schema


def test_yield_raw_schema_valid(df_yield_raw, params):
    """Les vraies donnees de rendement brutes doivent passer la validation sans erreur."""
    build_yield_raw_schema(params).validate(df_yield_raw, lazy=True)


def test_weather_schema_valid(df_weather, params):
    """Les vraies donnees meteo brutes doivent passer la validation sans erreur."""
    build_weather_schema(params).validate(df_weather, lazy=True)


def test_ndvi_schema_valid(df_ndvi, params):
    """Les vraies donnees NDVI brutes doivent passer la validation sans erreur."""
    build_ndvi_schema(params).validate(df_ndvi, lazy=True)


def test_weather_schema_rejects_aberrant_temperature(df_weather, params):
    """On fabrique volontairement une temperature absurde (999 degres) et on verifie que le
    schema la rejette bien (leve une SchemaErrors)."""
    df_bad = df_weather.copy()
    df_bad.loc[0, "avg_temp_nasa"] = 999.0
    with pytest.raises(SchemaErrors):
        build_weather_schema(params).validate(df_bad, lazy=True)


def test_ndvi_schema_rejects_out_of_range_value(df_ndvi, params):
    """Le NDVI doit toujours etre entre -1 et 1 : on injecte 5.0 (impossible) et on verifie
    que le schema le refuse."""
    df_bad = df_ndvi.copy()
    first_ndvi_col = [c for c in df_bad.columns if c.startswith("ndvi_")][0]
    df_bad.loc[0, first_ndvi_col] = 5.0
    with pytest.raises(SchemaErrors):
        build_ndvi_schema(params).validate(df_bad, lazy=True)


def test_yield_schema_rejects_bad_fips_length(df_yield_raw, params):
    """Un code FIPS doit faire 5 caracteres : on en met un de longueur 1 et on verifie que le
    schema le rejette."""
    df_bad = df_yield_raw.copy()
    df_bad.loc[0, "fips"] = "1"
    with pytest.raises(SchemaErrors):
        build_yield_raw_schema(params).validate(df_bad, lazy=True)
