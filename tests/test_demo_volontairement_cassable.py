"""Test special utilise pendant la demo orale pour montrer un ECHEC CONTROLE du pipeline.

Normalement ce test passe toujours (DEMO_BREAK vaut False). Mais si on lance
`python scripts/demo_echec_controle.py --defaut manquant`, ce script met la variable
d'environnement DEMO_BREAK_PANDERA_TEST=1 AVANT de relancer la validation -- ce test injecte
alors volontairement une valeur manquante dans une COPIE des donnees meteo, pour prouver a
l'oral que nos controles qualite detectent vraiment un probleme (et ne laissent pas passer des
donnees invalides). Les vraies donnees sur le disque ne sont jamais modifiees.
"""

from __future__ import annotations

import os

DEMO_BREAK = os.environ.get("DEMO_BREAK_PANDERA_TEST", "0") == "1"


def test_demo_breakable_missing_value_in_weather(df_weather):
    df = df_weather.copy()  # copie : on ne touche jamais au vrai fichier meteo
    if DEMO_BREAK:
        # Mode demo seulement : on casse volontairement une valeur pour voir le test echouer.
        df.loc[0, "avg_temp_nasa"] = None
    assert df["avg_temp_nasa"].notna().all(), (
        "Valeur manquante detectee dans la meteo -> le pipeline doit s'arreter ici "
        "(ceci est l'echec controle demontre a l'oral, pas un vrai bug)."
    )
