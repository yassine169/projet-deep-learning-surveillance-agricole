"""Tests de qualite : valeurs manquantes, doublons, valeurs aberrantes sous seuil."""
from __future__ import annotations


def test_merged_dataset_has_no_missing_values(df_merged, params):
    missing_ratio = df_merged.isna().any(axis=1).mean()
    assert missing_ratio <= params["quality_thresholds"]["max_missing_ratio"], (
        f"Taux de valeurs manquantes ({missing_ratio:.4f}) au-dessus du seuil autorise."
    )


def test_yield_clean_has_no_duplicates(df_yield_clean):
    n_duplicates = df_yield_clean.duplicated().sum()
    assert n_duplicates == 0, f"{n_duplicates} doublon(s) exact(s) restant(s) apres nettoyage."


def test_yield_within_plausible_range(df_merged, params):
    thr = params["quality_thresholds"]
    assert (df_merged["yield_hg_ha"] > thr["yield_min"]).all(), "Rendement <= 0 detecte."
    assert (df_merged["yield_hg_ha"] <= thr["yield_max"]).all(), "Rendement au-dessus du plafond plausible."


def test_ndvi_within_plausible_range(df_merged, params):
    thr = params["quality_thresholds"]
    assert df_merged["ndvi_mean"].between(thr["ndvi_min"], thr["ndvi_max"]).all()


def test_temperatures_within_plausible_range(df_merged, params):
    thr = params["quality_thresholds"]
    for col in ["avg_temp_kaggle", "avg_temp_nasa"]:
        assert df_merged[col].between(thr["temp_min_c"], thr["temp_max_c"]).all(), (
            f"Temperature hors plage plausible dans la colonne {col}."
        )


def test_only_configured_countries_present(df_merged, params):
    unexpected = set(df_merged["country"].unique()) - set(params["countries"].keys())
    assert not unexpected, f"Pays inattendu(s) dans le dataset final : {unexpected}"
