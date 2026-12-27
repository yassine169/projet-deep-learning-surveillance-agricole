# Projet 7 — Surveillance agricole par télédétection

Prédiction du rendement du maïs (Iowa, USA) à partir de trois sources multimodales :
rendement par comté (USDA NASS QuickStats), météo (NASA POWER) et végétation (NDVI
Sentinel-2 via Google Earth Engine, masqué nuages + cultures). Projet ING5 Data Science & IA
— Module Deep Learning, Khedimi Yassine & Riahi Fedi.

Ce dépôt contient l'intégralité du projet : **Tâche 3** (pipeline DataOps + étude et
architecture de fusion multimodale), **Tâche 4** (implémentation et entraînement des modèles),
**Tâche 5** (évaluation approfondie, robustesse, explicabilité, optimisation Optuna),
**Tâche 6** (packaging, API de prédiction, conteneurisation, monitoring, détection de dérive
et réentraînement automatique). Voir `docs/` pour le détail de chaque partie et
`docs/figures/architecture_mlops_complete.png` pour le schéma d'architecture complet.

> **Changement de jeu de données (2026-11-29)** : ce projet utilisait initialement un jeu de
> données Kaggle multi-pays (2008-2013) avec un NDVI simulé par bruit aléatoire. Il a été
> remplacé par un jeu de données **réellement collecté, de bout en bout** : rendement du maïs
> par comté (USDA NASS QuickStats, 273 lignes brutes), NDVI réel mensuel (Google Earth Engine /
> Sentinel-2, masqué par culture et par nuages, 297 lignes), météo (NASA POWER), sur les comtés
> de l'Iowa, 2019-2021. Les trois modalités ont été validées par exécution réelle (pas
> seulement par le code) — voir `docs/DATA_CARD.md` pour le détail, les chiffres mesurés et une
> anomalie détectée mais non totalement résolue (NDVI identique sur certains comtés).

## Installation

Le projet utilise un environnement virtuel dédié (ne jamais installer les dépendances dans
le Python système).

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt      # Windows
# source .venv/bin/activate && pip install -r requirements.txt   # Linux/Mac
```

Copier `.env.example` en `.env` et renseigner les identifiants nécessaires à la collecte
réelle (voir "Identifiants nécessaires pour la collecte réelle" ci-dessous) — ce fichier n'est
jamais versionné.

## Mode par défaut vs mode réel

`configs/params.yaml` a `yield.source: real` et `ndvi.source: real` par défaut — le pipeline
appelle réellement USDA NASS et Google Earth Engine, **à condition que `.env` soit renseigné**
(voir ci-dessous). **Sans ces identifiants (ex. en CI, ou sur une machine fraîchement clonée),
chaque module bascule automatiquement et silencieusement sur un repli simulé** (petit jeu de
comtés fictifs, `region.fixture_fips`, valeurs par bruit contrôlé — jamais présentées comme
réelles), pour ne jamais bloquer le pipeline. Le log indique toujours quelle source a
effectivement été utilisée (`real` ou `simulated (fallback)`).

## Identifiants nécessaires pour la collecte réelle

| Source | Identifiant | Où l'obtenir |
|---|---|---|
| Rendement (USDA NASS QuickStats) | `NASS_KEY` | https://quickstats.nass.usda.gov/api → "Request an API Key" (clé reçue par email quasi instantanément) |
| NDVI réel (Google Earth Engine) | Compte de service (`GEE_SERVICE_ACCOUNT_EMAIL`, `GEE_SERVICE_ACCOUNT_KEY_FILE`, `GEE_PROJECT`) | Voir procédure détaillée ci-dessous |
| Météo (NASA POWER) | Aucun — API publique gratuite | — |

### Procédure Google Earth Engine (validée, ~15-30 min)

1. S'inscrire à Earth Engine : https://earthengine.google.com/signup/ (usage recherche/non
   commercial, approbation quasi instantanée).
2. Créer un projet Google Cloud (https://console.cloud.google.com/) et y **activer l'API
   "Google Earth Engine API"** (Bibliothèque d'API).
3. Créer un **compte de service** (IAM et administration → Comptes de service), puis une **clé
   JSON** pour ce compte (onglet "Clés" → Ajouter une clé → JSON) — fichier à garder hors Git.
4. **Enregistrer le projet** (pas juste le compte de service) pour Earth Engine :
   `https://console.cloud.google.com/earth-engine/configuration?project=<ID_PROJET>` — étape
   découverte en pratique, différente de ce que documente la procédure Earth Engine générique.
5. Accorder au compte de service le rôle IAM **"Éditeur de ressources Earth Engine (bêta)"**
   (IAM et administration → IAM → Accorder l'accès) — sans ce rôle, erreur
   `Permission 'earthengine.computations.create' denied`.
6. Remplir `.env` :
   ```
   GEE_SERVICE_ACCOUNT_EMAIL=<compte>@<projet>.iam.gserviceaccount.com
   GEE_SERVICE_ACCOUNT_KEY_FILE=/chemin/vers/la/cle.json
   GEE_PROJECT=<ID_PROJET>
   ```

Une fois `.env` renseigné, `make pipeline` utilise automatiquement les identifiants réels. En
cas d'échec (quota, identifiants invalides...), repli automatique sur le mode simulé, jamais de
blocage du pipeline.

## Récupérer les données

Les données brutes/traitées sont suivies par **DVC**, pas par Git (jamais de CSV/images
lourds dans Git). Le remote configuré pour ce projet est un simple **dossier local**
(`dvc_remote_local/`, à la racine du dépôt, ignoré par Git) :

```bash
git clone <url-du-depot>
cd "Deep_learning project"
dvc pull     # recupere data/ (raw/interim/processed) depuis dvc_remote_local/
```

## Exécuter le pipeline

```bash
make pipeline      # equivaut a : .venv/Scripts/python -m dvc repro
make test          # pytest (51 tests : qualite donnees, modele, API/serving)
make lint          # ruff
```

`dvc repro` reconstruit tout le pipeline (ingestion → validation → nettoyage → alignement →
découpage → tests de qualité) **en une seule commande**, et ne rejoue que les étapes dont une
dépendance (code, données ou paramètre) a changé.

```bash
.venv/Scripts/python -m dvc dag        # visualiser le graphe des etapes
.venv/Scripts/python -m dvc status     # voir ce qui serait rejoue
```

## Entraînement des modèles (Tâche 4)

5 variantes de modèle, toutes assemblées depuis `configs/models/*.yaml` par
`src/models/multimodal.py` (changer d'encodeur/fusion = changer un fichier YAML, jamais le code) :
`unimodal_weather`, `unimodal_ndvi`, `unimodal_county`, `fusion_simple` (concaténation),
`fusion_retenue` (FiLM + GMU conditionné par le comté, Tâche 3).

```bash
python -m src.train --model-config configs/models/fusion_retenue.yaml   # entraine 5 graines, sauvegarde le meilleur
python -m src.evaluate --variant fusion_retenue                         # metriques test + ablation + graphiques
python -m src.analyze_results                                           # tableau comparatif + analyse (reports/results_table.csv)
```

Ou directement via le pipeline DVC (entraine/evalue les 5 variantes automatiquement) :

```bash
make pipeline      # inclut maintenant train@<variant> + evaluate@<variant> + analyze_results
```

**Consulter les expériences suivies par MLflow** (paramètres, métriques par époque, hash du
commit Git, artefacts) :

```bash
make mlflow-ui-setup   # une seule fois : cree l'environnement dedie .venv-mlflow-ui/
make mlflow-ui         # lance l'interface -> http://localhost:5000
```

> **Pourquoi un environnement séparé ?** Le paquet complet `mlflow` (nécessaire pour l'interface
> web — `mlflow-skinny`, utilisé dans `.venv` pour l'entraînement, ne l'embarque pas) installe
> `pyarrow` comme dépendance, qui **casse le chargement des DLL de PyTorch sous Windows**
> (`torch` devient inutilisable, y compris pour l'entraînement). Problème réel rencontré en
> préparant la démo, diagnostiqué précisément (import isolé de chaque paquet) et contourné en
> isolant `mlflow` complet dans son propre environnement (`requirements-mlflow-ui.txt`), qui ne
> contient jamais PyTorch — donc jamais ce conflit.

puis ouvrir `http://localhost:5000` dans le navigateur.

**Résultat clé Tâche 4 (voir `docs/rapport/rapport_tache4.pdf`)** : avec les hyperparamètres
par défaut, le modèle météo seule obtient le meilleur RMSE de test — la fusion n'apporte pas de
gain mesuré, un résultat négatif rigoureusement établi (3 graines, ablations) plutôt que caché.
`fusion_retenue` reste cependant nettement plus robuste à une modalité masquée au test que
`fusion_simple`. **Ce résultat est nuancé en Tâche 5** : après optimisation Optuna,
`fusion_retenue_optimized` revient quasiment à parité avec la météo seule, et la généralise
mieux en cas de décalage temporel — voir ci-dessous.

## Évaluation approfondie, optimisation, explicabilité (Tâche 5)

```bash
make optimize       # Optuna (15 essais/variante, 5 variantes) -> configs/models/*_optimized.yaml
make robustness      # modalite manquante/bruit/incoherence + decalage temporel train->test
make explain         # Shapley exact, importance par permutation, fidelite, sanity check
make model-select    # choisit le modele final + l'enregistre dans le registre MLflow (alias "production")
make report-tache5   # genere docs/rapport/rapport_tache5.pdf
```

**Modèle final retenu** : `fusion_retenue_optimized` (RMSE test 14,934 ± 0,673 bu/acre, quasi
à parité avec `unimodal_weather`), choisi pour sa robustesse aux modalités manquantes et sa
meilleure généralisation en cas de décalage temporel — voir `docs/MODEL_CARD.md` et
`docs/rapport/rapport_tache5.pdf` pour l'analyse complète (bootstrap, Wilcoxon, Shapley,
sanity checks).

## Déploiement, API, monitoring, réentraînement (Tâche 6)

**API de prédiction** (FastAPI, charge le modèle depuis le registre MLflow, jamais un fichier
copié à la main) :

```bash
.venv/Scripts/python -m uvicorn src.serving.api:app --port 8000
# puis : curl http://localhost:8000/health
#        curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
#             -d '{"fips":"19013","avg_temp_nasa":22.5,"rainfall_mm_nasa":650.0,"ndvi_04":0.3,...}'
```

Endpoints : `/predict`, `/explain` (Shapley par exemple, bonus), `/health`, `/model-info`,
`/metrics` (Prometheus). Démo interactive : `.venv/Scripts/python -m streamlit run
app/demo_predict.py`.

**Stack complète conteneurisée** (API + interface MLflow + démo + Prometheus + Grafana) :

```bash
make docker-prepare-db   # genere une copie du registre MLflow aux chemins compatibles conteneur
make docker-up           # docker compose up --build (ports : api=8010, demo=8511, prometheus=9091, grafana=3002)
make docker-down
```

> **Pourquoi `docker-prepare-db` ?** MLflow enregistre les chemins d'artefacts en absolu, au
> format de la machine qui a entraîné les modèles — illisibles depuis un conteneur Linux.
> `scripts/prepare_docker_mlflow_db.py` génère une copie du registre (jamais le `mlflow.db` du
> host) avec les chemins réécrits vers le point de montage du conteneur.

**Monitoring et réentraînement** :

```bash
.venv/Scripts/python -m src.monitoring.drift_scenario   # simule une derive progressive + alerte KS
.venv/Scripts/python -m src.monitoring.retrain_loop      # boucle champion/challenger + promotion MLflow
```

Dashboard Grafana provisionné automatiquement (débit, latence p95, taux d'erreur, modalités
manquantes). Voir `docs/MODEL_CARD.md` (section "Conditions de déploiement et de
surveillance") pour le détail des seuils et de la boucle de promotion.

## Structure du dépôt

```
configs/        parametres externalises (params.yaml) — aucun chemin/seuil code en dur ailleurs
configs/models/ une config par variante de modele — unimodal_*, fusion_simple, fusion_retenue,
                variantes d'ablation (_late, _no_moddrop, _no_countyunk) et optimisees (_optimized)
data/           raw/ interim/ processed/ — suivi par DVC, ignore par Git
models/         checkpoints entraines (model.pt, vocabulaire de comtes, config) par variante
mlruns/ mlflow.db   suivi + registre MLflow (experiences, alias "production") — ignores par Git
src/
  common/       config, logging, graines aleatoires, rapports de stats partages
  ingestion/    un module par modalite (rendement USDA NASS, meteo NASA POWER, NDVI Earth Engine)
  validation/   schemas et controles qualite (Pandera)
  preprocessing/ nettoyage, decoupage train/val/test par comte (sans fuite)
  alignment/    jointure des modalites par cle (fips, year)
  data/         Dataset PyTorch multimodal + fonction collate
  models/       encodeurs/ fusion/ heads/ + assemblage
  evaluation/   tests statistiques (bootstrap CI, Wilcoxon) — Tache 5
  optimization/ recherche d'hyperparametres Optuna — Tache 5
  serving/      API FastAPI, schemas Pydantic, chargement MLflow, pretraitement d'inference — Tache 6
  monitoring/   detection de derive, boucle de reentrainement champion/challenger — Tache 6
  train.py      entrainement (5 graines, early stopping, suivi MLflow)
  evaluate.py / evaluate_rigorous.py   metriques finales + ablations + IC bootstrap
  explainability.py   Shapley, importance par permutation, fidelite, sanity check
  robustness_eval.py / robustness_distribution_shift.py   robustesse et decalage temporel
  model_selection.py   choix du modele final + enregistrement MLflow (alias "production")
tests/          tests unitaires, qualite des donnees, modele, API/serving
docs/           rapports, model/data card, diagrammes d'architecture, enonces des taches
reports/        statistiques, metriques et graphiques generes automatiquement (non versionnes)
scripts/        utilitaires (detection de derive, benchmark API, diagrammes, rapports PDF)
app/            dashboard Streamlit (pipeline) + demo de prediction (app/demo_predict.py)
docker/         Dockerfile MLflow, config Prometheus, provisioning Grafana
Dockerfile.api, docker-compose.yml   conteneurisation de l'API/demo/MLflow/monitoring (Tache 6, C)
```

## Documents clés

- `docs/DATA_CARD.md` — sources, licences, volumes, biais connus, donnees personnelles (Tache 6, E)
- `docs/MODEL_CARD.md` — usage, performances, robustesse, risques, conditions de deploiement (Tache 6, E)
- `docs/justification_outils.md` — pourquoi chaque outil a ete choisi
- `docs/partie_B_fusion.md` — etude de fusion multimodale et architecture proposee (Tache 3)
- `docs/figures/architecture_mlops_complete.png` — schema d'architecture complet (Tache 6, E)
- `docs/rapport/rapport.pdf` — rapport Tache 3
- `docs/rapport/rapport_tache4.pdf` — rapport Tache 4 (baselines, fusion, resultats, analyse)
- `docs/rapport/rapport_tache5.pdf` — rapport Tache 5 (evaluation, robustesse, explicabilite)
