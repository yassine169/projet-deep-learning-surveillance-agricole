from __future__ import annotations

import os

DEMO_BREAK = os.environ.get("DEMO_BREAK_PANDERA_TEST", "0") == "1"


def test_demo_breakable_missing_value_in_weather(df_weather):
    df = df_weather.copy()
    if DEMO_BREAK:
        df.loc[0, "avg_temp_nasa"] = None
    assert df["avg_temp_nasa"].notna().all(), (
        "Valeur manquante detectee dans la meteo -> le pipeline doit s'arreter ici "
        "(ceci est l'echec controle demontre a l'oral, pas un vrai bug)."
    )
