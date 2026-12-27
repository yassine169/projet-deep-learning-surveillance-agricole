# Model Card — fusion_retenue_optimized (prédiction du rendement du maïs, Iowa)

Rédigée selon Mitchell et al., *Model Cards for Model Reporting*, FAT* 2019 (Tâche 5, Partie F.4).

## Usage prévu

- **Tâche** : régression — prédire le rendement du maïs (bu/acre) d'un comté de l'Iowa pour une
  année donnée, à partir de trois modalités : identité du comté, météo agrégée (température,
  précipitations), indice de végétation NDVI mensuel (avril-octobre).
- **Usage prévu** : démonstrateur pédagogique / recherche (projet universitaire). **Non destiné**
  à une décision agricole ou financière réelle sans validation supplémentaire (voir Limites).
- **Utilisateurs prévus** : étudiants, enseignants, démonstration technique (Tâche 6 : API).

## Données

- Sources réelles : USDA NASS QuickStats (rendement), NASA POWER (météo), Google Earth
  Engine/Sentinel-2 (NDVI, masqué nuages + cultures via USDA CDL).
- Portée : comtés de l'Iowa, 2019-2021 (3 années), ~267 lignes après fusion des 3 modalités.
- Découpage train/val/test **par comté** (jamais par ligne), pour éviter toute fuite d'identité
  de comté entre les ensembles — voir `docs/DATA_CARD.md` pour le détail complet.

## Architecture

FiLM + GMU conditionné par le comté (`src/models/fusion/film_gmu.py`) : le comté module, via
FiLM, les représentations météo/NDVI ; une porte GMU pondère leur combinaison. Hyperparamètres
optimisés par Optuna (Tâche 5, Partie B) : repr_dim=32, batch_size=64, modality_dropout=0,085,
county_unk_dropout=0,033 — 13 601 paramètres (58,7 Ko).

## Performances

| Métrique (test) | Valeur |
|---|---|
| RMSE (moyenne ± écart-type, 5 graines) | **14,934 ± 0,673** bu/acre |
| Latence p50 / p95 (CPU) | 0,688 / 1,062 ms |
| Taille du modèle | 13 601 paramètres, 58,7 Ko |

**Comparaison** : `unimodal_weather` (config par défaut) obtient un RMSE très proche (14,362 ±
0,100) ; `fusion_retenue` (config par défaut, non optimisée) était nettement moins bon
(16,358 ± 0,360) — l'optimisation d'hyperparamètres ferme la quasi-totalité de l'écart entre la
fusion et la météo seule observé en Tâche 4. Voir Tâche 5 §3 et §7 pour la discussion complète.
Les IC bootstrap et l'analyse d'erreurs ci-dessous ont été calculés sur la configuration **par
défaut** de `fusion_retenue` (avant optimisation) — voir limite assumée en fin de section.

### Performance par sous-groupe

Analyse d'erreur par comté (test, n=41) : les pires prédictions se concentrent sur quelques
comtés qui apparaissent sur plusieurs années (GREENE, CARROLL) avec des erreurs dans les deux
sens — signe d'un effet comté systématique plutôt que d'un bruit aléatoire, cohérent avec le
fait que ces comtés sont "inconnus" du modèle (jamais vus à l'entraînement, split par entité).

## Robustesse

- **Modalités manquantes** : robuste au masquage du comté (effet nul, de nature architecturale —
  le comté conditionne FiLM mais n'est jamais masqué) ; dégradation progressive et modérée si la
  météo manque (+5,3 RMSE à 100% manquant) ; insensible, voire légèrement amélioré, si le NDVI
  manque (cohérent avec la qualité de donnée NDVI documentée comme limite).
- **Bruit/aberrants** : très sensible à un bruit même modéré sur la météo (RMSE presque doublé à
  1σ de bruit gaussien ; +8,4 dès 10% de valeurs aberrantes) — la qualité de la météo d'entrée est
  le facteur dominant de la fiabilité du modèle en production.
- **Incohérence inter-modalités** : le modèle suit activement une météo mélangée (corrélation
  0,17 avec les prédictions cohérentes) mais ignore largement un NDVI mélangé (corrélation 0,84).
- **Décalage temporel (train 2019→test 2021)** : le classement s'inverse par rapport au split
  principal — `fusion_retenue` dégrade moins (RMSE 20,79 ± 2,73) que `unimodal_weather`
  (26,30 ± 1,68), car la météo (quasi constante au sein d'une année, un seul point pour tout
  l'État) généralise mal d'une année à l'autre, alors que la fusion s'appuie aussi sur le comté
  (recouvrement train/test 92,9% ici) et le NDVI. Renforce le choix de `fusion_retenue` comme
  modèle final malgré un RMSE brut légèrement supérieur sur le split principal.

**Limite assumée** : les résultats de robustesse et d'explicabilité ci-dessus (ainsi que l'IC
bootstrap et l'analyse d'erreurs de la section Performances) ont été calculés sur la
configuration **par défaut** de `fusion_retenue`, avant l'optimisation Optuna. L'architecture est
identique entre les deux configurations (seuls les hyperparamètres changent), et l'ablation de
masquage du comté confirme une dégradation nulle (0,0) également sur la configuration optimisée —
mais les autres résultats qualitatifs n'ont pas été re-vérifiés numériquement sur
`fusion_retenue_optimized`, le modèle réellement enregistré en production (alias `production` du
registre MLflow). Piste d'amélioration pour une itération future.

## Limites connues

- **NDVI parfois identique entre comtés** : anomalie détectée mais non totalement résolue
  (voir `docs/DATA_CARD.md`) — limite la fiabilité du signal NDVI sur certains comtés.
- **Météo simplifiée** : un seul point de mesure pour tout l'État de l'Iowa (pas de granularité
  par comté) — fragilité documentée depuis la Tâche 3.
- **Généralisation à un nouveau comté** : le découpage par entité empêche structurellement
  l'apprentissage d'un effet de comté généralisable à un comté jamais vu (le token "comté
  inconnu" est utilisé systématiquement pour val/test) — voir `docs/rapport/rapport_tache4.md`
  §4.4 pour l'analyse complète du problème et du correctif (county UNK dropout).
- **Faible volume de données** (3 années, ~267 lignes) : les intervalles de confiance sont larges,
  à interpréter avec prudence.
- **Pas de tâche de classification** : seule la régression du rendement est couverte (le stress
  hydrique mentionné dans des versions antérieures du cahier des charges n'est pas implémenté).

## Risques et biais

- Risque d'usage abusif : une prédiction présentée comme certaine pourrait influencer une
  décision agricole réelle (assurance, financement) sans en avoir la fiabilité statistique.
- Biais géographique : seul l'Iowa est couvert ; aucune garantie de transférabilité à un autre
  État ou pays.
- Biais temporel : seules 3 années récentes (2019-2021) sont couvertes ; le modèle n'a jamais vu
  d'année climatiquement extrême en dehors de celles-ci.

## Traçabilité

Enregistré dans le registre de modèles MLflow (`sqlite:///mlflow.db`, alias `production`),
avec le hash du commit Git et du `dvc.lock` associés à l'entraînement — voir
`reports/model_selection.json`.

## Conditions de déploiement et de surveillance (Tâche 6)

- **Service** : API FastAPI (`src/serving/api.py`), conteneurisée (`Dockerfile.api`,
  multi-stage, utilisateur non-root), orchestrée avec `docker-compose.yml` (API, interface
  MLflow, démo Streamlit, Prometheus, Grafana). Le modèle est **toujours** chargé depuis le
  registre MLflow via l'alias `production` au démarrage — jamais depuis un fichier copié à la
  main — garantissant que le service sert exactement le modèle tracé en traçabilité ci-dessus.
- **Endpoints** : `/predict` (prédiction + modalités manquantes signalées + IC bootstrap),
  `/explain` (Shapley par exemple, bonus), `/health`, `/model-info` (métriques de référence,
  version, hash git), `/metrics` (format Prometheus).
- **Performance mesurée** (hors conteneur, machine de développement) : latence p50=29,8 ms /
  p95=44,7 ms en séquentiel ; ~60 req/s en concurrent à 8 workers
  (`reports/api_performance.json`, `scripts/benchmark_api.py`).
- **Surveillance technique** : Prometheus scrape `/metrics` (requêtes par endpoint/statut,
  latence, modalités manquantes) ; dashboard Grafana provisionné automatiquement
  (`docker/monitoring/grafana/provisioning/`) avec 4 panels (débit, latence p95, taux
  d'erreur, modalités manquantes).
- **Surveillance de la dérive** : tests de Kolmogorov-Smirnov sur les features météo/NDVI et
  sur la distribution des prédictions, comparées à la référence d'entraînement
  (`src/monitoring/drift_scenario.py`) — alerte si p-value < 0,05. **Limite assumée** : le test
  de dérive sur les prédictions déclenche un signal dès le premier batch de production, pour
  une raison architecturale documentée (tous les comtés de production sont "inconnus" du
  modèle par construction du split par entité) et non une vraie dérive — à interpréter avec ce
  contexte, pas comme une alarme brute.
- **Réentraînement** : boucle champion/challenger (`src/monitoring/retrain_loop.py`) —
  challenger entraîné sur train+val combinés (simulant l'arrivée de nouvelles données),
  comparé au champion sur le test tenu à l'écart ; promotion (déplacement de l'alias
  `production`) si l'amélioration de RMSE dépasse une marge de 1,0 bu/acre (choisie sous la
  demi-largeur de l'IC bootstrap du champion ~3,2, mais au-dessus de 0 pour ne pas promouvoir
  sur du seul bruit d'entraînement). **Démontré en conditions réelles** le 2026-12-25 : un
  challenger a battu le champion (amélioration 1,73 > marge), déclenchant une promotion
  effective en version 3 du registre — annulée manuellement ensuite (`reports/retrain_loop.json`,
  champ `note_demo`) pour rester cohérent avec les analyses détaillées de la Tâche 5, toutes
  réalisées sur la version 2. En production réelle (hors démonstration), la version 3 serait
  restée active sans action manuelle.
- **Rollback** : changer l'alias `production` vers une version antérieure du registre MLflow
  suffit à revenir en arrière (aucun redéploiement de code ni de conteneur nécessaire).

## Risques liés au déploiement (complète la section "Risques et biais")

- **Confiance excessive dans l'API** : `/predict` renvoie une valeur unique + un intervalle de
  confiance global (pas par requête) ; un utilisateur pourrait ignorer que cet intervalle est
  calculé sur le jeu de test global, pas recalculé pour chaque comté/année interrogés.
- **Promotion automatique mal calibrée** : une marge de promotion trop basse pourrait faire
  osciller le modèle de production sur du bruit d'entraînement ; une marge trop haute retarde
  une vraie amélioration. La marge actuelle (1,0 bu/acre) est un choix documenté, pas une
  validation statistique formelle — à revoir avec plus de cycles de réentraînement observés.
- **Fausse alerte de dérive** : voir la limite assumée ci-dessus — un opérateur non informé du
  contexte architectural pourrait déclencher des réentraînements inutiles.
- **Disponibilité** : aucune haute disponibilité (un seul conteneur API, pas de réplication) —
  adapté à un démonstrateur, pas à un usage de production à fort trafic.
