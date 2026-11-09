"""Test volontairement "cassable", pour la démonstration orale (livrable
"échec contrôlé d'un test de qualité").

Par défaut ce test passe normalement (la variable d'environnement n'est pas
définie). Pendant la démo, lance-le avec la variable activée pour casser
volontairement les données et montrer un ÉCHEC RÉEL du contrôle qualité,
en direct devant le jury :

    DEMO_BREAK_PANDERA_TEST=1 .venv/Scripts/python -m pytest tests/test_demo_volontairement_cassable.py -v

(voir aussi scripts/demo_echec_controle.py pour une démonstration autonome,
plus parlante, qui casse une copie des données et montre l'arrêt du pipeline
avec un message explicatif).
"""
from __future__ import annotations

import os

DEMO_BREAK = os.environ.get("DEMO_BREAK_PANDERA_TEST", "0") == "1"


def test_demo_breakable_missing_value_in_weather(df_weather):
    df = df_weather.copy()
    if DEMO_BREAK:
        df.loc[0, "avg_temp_nasa"] = None  # casse volontairement la donnee pour la demo
    assert df["avg_temp_nasa"].notna().all(), (
        "Valeur manquante detectee dans la meteo -> le pipeline doit s'arreter ici "
        "(ceci est l'echec controle demontre a l'oral, pas un vrai bug)."
    )
