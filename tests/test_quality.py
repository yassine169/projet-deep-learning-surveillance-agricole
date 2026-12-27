"""Tests de QUALITE DES DONNEES (Tache 3, A.2 point 5, 2e categorie demandee) : taux de
valeurs manquantes, doublons, valeurs aberrantes -- chacun compare a un seuil defini dans
configs/params.yaml (section quality_thresholds), pas a une valeur ecrite en dur ici.
"""

from __future__ import annotations


def test_merged_dataset_has_no_missing_values_in_core_columns(df_merged, params):
    """Les colonnes indispensables (identifiant, annee, rendement, meteo) ne doivent jamais
    etre vides apres la fusion -- sinon une ligne entiere serait inutilisable pour entrainer
    le modele."""
    core_columns = ["fips", "year", "yield_bu_ac", "avg_temp_nasa", "rainfall_mm_nasa"]
    missing_ratio = df_merged[core_columns].isna().any(axis=1).mean()
    assert missing_ratio <= params["quality_thresholds"]["max_missing_ratio"], (
        f"Taux de valeurs manquantes ({missing_ratio:.4f}) au-dessus du seuil autorise sur les colonnes cles."
    )


def test_ndvi_null_ratio_under_threshold(df_merged, params):
    """Le NDVI (satellite) peut manquer un peu a cause des nuages qui bloquent la vue -- un
    petit taux de valeurs manquantes est tolere, mais pas au-dela d'un seuil."""
    ndvi_cols = [c for c in df_merged.columns if c.startswith("ndvi_")]
    assert ndvi_cols, "Aucune colonne NDVI mensuelle trouvee dans le dataset fusionne."
    null_ratio = df_merged[ndvi_cols].isna().mean().mean()
    assert null_ratio <= params["quality_thresholds"]["ndvi_max_null_ratio"], (
        f"Taux de valeurs NDVI manquantes ({null_ratio:.4f}) au-dessus du seuil "
        "(nuages trop frequents sur la periode choisie ?)."
    )


def test_yield_clean_has_no_duplicate_fips_year(df_yield_clean):
    """Apres nettoyage, il ne doit plus exister deux lignes pour le meme (comte, annee) --
    sinon le rendement de ce comte serait compte deux fois."""
    n_duplicates = df_yield_clean.duplicated(subset=["fips", "year"]).sum()
    assert n_duplicates == 0, f"{n_duplicates} doublon(s) (fips, year) restant(s) apres nettoyage."


def test_yield_within_plausible_range(df_merged, params):
    """Le rendement doit rester dans une plage de valeurs physiquement plausibles pour du
    mais (ni negatif, ni absurdement eleve) -- un bon indicateur d'une erreur de saisie."""
    thr = params["quality_thresholds"]
    assert (df_merged["yield_bu_ac"] > thr["yield_min"]).all(), "Rendement <= 0 detecte."
    assert (df_merged["yield_bu_ac"] <= thr["yield_max"]).all(), "Rendement au-dessus du plafond plausible."


def test_ndvi_within_plausible_range(df_merged, params):
    """Le NDVI est mathematiquement toujours compris entre -1 et 1 ; toute valeur en dehors
    signale un bug de calcul ou de collecte."""
    thr = params["quality_thresholds"]
    ndvi_cols = [c for c in df_merged.columns if c.startswith("ndvi_")]
    for col in ndvi_cols:
        valid = df_merged[col].dropna()
        assert valid.between(thr["ndvi_min"], thr["ndvi_max"]).all(), f"NDVI hors plage plausible dans {col}."


def test_temperatures_within_plausible_range(df_merged, params):
    """Une temperature moyenne annuelle en Iowa doit rester dans une fourchette realiste --
    une valeur hors plage (ex. 999) indiquerait un code "donnee manquante" mal filtre."""
    thr = params["quality_thresholds"]
    assert df_merged["avg_temp_nasa"].between(thr["temp_min_c"], thr["temp_max_c"]).all(), (
        "Temperature hors plage plausible dans la colonne avg_temp_nasa."
    )


def test_fips_codes_have_expected_length(df_merged):
    """Un code FIPS americain fait toujours exactement 5 caracteres (2 pour l'Etat + 3 pour
    le comte) -- une longueur differente signale une erreur de formatage (ex. zero perdu)."""
    assert (df_merged["fips"].str.len() == 5).all(), "Un code FIPS ne fait pas 5 caracteres."


def test_no_excessive_identical_ndvi_across_counties(df_merged, params):
    """Detecte les comtes qui partagent des valeurs NDVI strictement identiques (meme annee).

    Un bug reel a ete detecte lors de la collecte Earth Engine (voir docs/DATA_CARD.md) : des
    groupes de comtes differents partagent des valeurs NDVI identiques au 15e chiffre pres,
    malgre des pixels de mais distincts et nombreux pour chacun -- cause non elucidee. Ce test
    ne masque pas le probleme (seuil deja eleve, voir configs/params.yaml) mais detecterait une
    AGGRAVATION de l'anomalie lors d'une future collecte.
    """
    ndvi_cols = [c for c in df_merged.columns if c.startswith("ndvi_")]
    duplicate_ratio_by_year = []
    for year, group in df_merged.groupby("year"):
        complete = group.dropna(subset=ndvi_cols)
        if len(complete) < 2:
            continue
        n_duplicated = complete.duplicated(subset=ndvi_cols, keep=False).sum()
        duplicate_ratio_by_year.append(n_duplicated / len(complete))

    if not duplicate_ratio_by_year:
        return
    overall_ratio = sum(duplicate_ratio_by_year) / len(duplicate_ratio_by_year)
    assert overall_ratio <= params["quality_thresholds"]["ndvi_max_duplicate_ratio"], (
        f"Taux de comtes avec NDVI strictement identique ({overall_ratio:.2%}) au-dessus du "
        "seuil deja eleve configure -- anomalie aggravee, a investiguer avant la Tache 4."
    )
