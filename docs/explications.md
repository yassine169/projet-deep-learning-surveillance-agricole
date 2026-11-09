# Journal de bord — Tâche 3

Ce fichier explique, en français simple, ce qu'on a fait à chaque étape et pourquoi. Il sert
de base pour le rapport et pour l'oral.

## Étape 0 — Initialisation du dépôt Git

**Ce qu'on a fait :** on a créé le dépôt Git (il n'existait pas) et on a commité l'état de
départ tel quel : le compte rendu de la Tâche 1, le notebook de la Tâche 2, et les 4 CSV
qu'il produit (`yield_df.csv`, `weather_nasa_power.csv`, `ndvi_simulated.csv`,
`dataset_final_projet7.csv`).

**Pourquoi :** avant de tout refactoriser, on garde une trace exacte du point de départ. Si
jamais on casse quelque chose, on peut toujours comparer avec `git show` sur ce premier
commit. C'est aussi la preuve, pour la soutenance, qu'on est bien parti du travail de la
Tâche 2 et pas d'un code réécrit de zéro.

## Étape 1 — Arborescence du dépôt + configuration externalisée

**Ce qu'on a fait :**
- Arborescence complète (`configs/`, `data/{raw,interim,processed}`, `src/{ingestion,
  validation, preprocessing, alignment, fusion}`, `tests/`, `docs/`, `reports/`, `scripts/`,
  `app/`), conforme à celle proposée par l'énoncé de la Tâche 3.
- `configs/params.yaml` : un seul fichier qui centralise tous les chemins, pays/coordonnées,
  années, seuils de qualité, graine aléatoire, stratégie de split, et le choix
  `ndvi.source: simulated|real`. Plus aucun de ces éléments ne sera écrit en dur dans le
  code.
- `src/common/` : trois petits modules réutilisés par toutes les étapes du pipeline —
  `config.py` (charge `params.yaml`), `logging_utils.py` (logs uniformes dans `logs/`),
  `seeding.py` (fixe toutes les graines aléatoires), `stats_report.py` (écrit un petit JSON
  de statistiques à chaque étape, dans `reports/`).
- Déplacement des données brutes de `data_raw/` vers `data/raw/` (la nouvelle structure DVC),
  et suppression de `data_clean/dataset_final_projet7.csv` du dépôt de travail (il reste
  consultable dans l'historique Git du commit de l'étape 0 ; il sera régénéré proprement par
  le pipeline dans `data/processed/`).
- Environnement virtuel dédié (`.venv/`) et `requirements.txt` figé.

**Pourquoi un environnement virtuel dédié :** le Python de la machine est une installation
système globale. Installer toutes les dépendances du projet dedans aurait pollué le reste du
système et rendu le projet non reproductible ailleurs. Un `venv` isole tout.

**Difficulté rencontrée et comment on l'a réglée (important pour le rapport) :** cette
machine Windows a le **Contrôle intelligent des applications (Smart App Control)** activé —
une protection qui bloque le chargement de fichiers compilés (DLL/.pyd) jugés "pas encore
assez réputés" par Microsoft, même s'ils viennent de PyPI (source légitime). On a eu
exactement ça avec les toutes dernières versions de `pydantic-core` (dépendance de Pandera
et MLflow) et de `rasterio` (dépendance de la collecte NDVI réelle) : `ImportError: DLL load
failed ... stratégie de contrôle d'application`.

On a diagnostiqué précisément la cause (et pas juste contourné au hasard) en lisant les
journaux d'évènements Windows (`Microsoft-Windows-CodeIntegrity/Operational`), qui montrent
explicitement un blocage "Smart App Control" sur le fichier `_pydantic_core...pyd`. On n'a
**pas désactivé** cette protection (ce serait une modification profonde et quasiment
irréversible de la sécurité de la machine, hors du cadre du projet). À la place, on a cherché
des versions un peu plus anciennes et déjà largement utilisées de ces mêmes bibliothèques
(`pydantic==2.6.4`/`pydantic_core==2.16.3`, `rasterio==1.3.11`) qui, elles, passent le
contrôle de réputation sans problème et restent compatibles avec le reste de
l'environnement. Tout est documenté et épinglé dans `requirements.txt` et détaillé dans
`docs/justification_outils.md`.

**Statut :** fait et vérifié (tous les imports testés individuellement avec succès dans
`.venv`).
