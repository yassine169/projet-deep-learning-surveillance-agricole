# Projet 7 — Surveillance agricole par télédétection

Prédiction du rendement du maïs (Iowa, USA) à partir de trois sources multimodales :
rendement par comté (USDA NASS QuickStats), météo (NASA POWER) et végétation (NDVI
Sentinel-2 via Google Earth Engine, masqué nuages + cultures). Projet ING5 Data Science & IA
— Module Deep Learning, Khedimi Yassine & Riahi Fedi.

Ce dépôt contient la **Tâche 3** (pipeline DataOps automatisé/testé/versionné + étude et
architecture de fusion multimodale) et la **Tâche 4** (implémentation et entraînement réel des
modèles : baselines unimodales, fusion simple, fusion retenue, suivi MLflow). Voir `docs/` pour
le détail de chaque partie.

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
make test          # pytest (33 tests)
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
python -m src.train --model-config configs/models/fusion_retenue.yaml   # entraine 3 graines, sauvegarde le meilleur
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
.venv/Scripts/python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```

puis ouvrir `http://localhost:5000` dans le navigateur.

**Résultat clé (voir `docs/rapport/rapport_tache4.pdf` pour l'analyse complète)** : le modèle
météo seule obtient le meilleur RMSE de test — la fusion n'apporte pas de gain mesuré sur ce
jeu de données, un résultat négatif rigoureusement établi (3 graines, ablations) plutôt que
caché. `fusion_retenue` reste cependant nettement plus robuste à une modalité masquée au test
que `fusion_simple`.

## Structure du dépôt

```
configs/        parametres externalises (params.yaml) — aucun chemin/seuil code en dur ailleurs
configs/models/ une config par variante de modele (Tache 4) — unimodal_*, fusion_simple, fusion_retenue
data/           raw/ interim/ processed/ — suivi par DVC, ignore par Git
models/         checkpoints entraines (model.pt, vocabulaire de comtes, config) par variante
src/
  common/       config, logging, graines aleatoires, rapports de stats partages
  ingestion/    un module par modalite (rendement USDA NASS, meteo NASA POWER, NDVI Earth Engine)
  validation/   schemas et controles qualite (Pandera)
  preprocessing/ nettoyage, decoupage train/val/test par comte (sans fuite)
  alignment/    jointure des modalites par cle (fips, year)
  data/         Dataset PyTorch multimodal + fonction collate (Tache 4)
  models/       encodeurs/ fusion/ heads/ + assemblage (Tache 4, Partie B/C)
  train.py      entrainement (3 graines, early stopping, suivi MLflow)
  evaluate.py   metriques finales + ablations modalite manquante + graphiques
  analyze_results.py  tableau comparatif unimodal/fusion + analyse (Partie E)
tests/          tests unitaires + tests de qualite des donnees + tests du modele
docs/           rapports, data card, justification des outils, etude de fusion
reports/        statistiques, metriques et graphiques generes automatiquement (non versionnes)
scripts/        utilitaires (demo d'echec controle, detection de derive, rapport qualite)
app/            dashboard Streamlit de suivi du pipeline + ajout de nouvelles donnees (bonus)
```

## Documents clés

- `docs/DATA_CARD.md` — sources, licences, volumes, biais connus, limites de la collecte reelle
- `docs/justification_outils.md` — pourquoi chaque outil a ete choisi
- `docs/partie_B_fusion.md` — etude de fusion multimodale et architecture proposee (Tache 3)
- `docs/rapport/rapport.pdf` — rapport final Tache 3
- `docs/rapport/rapport_tache4.pdf` — rapport final Tache 4 (baselines, fusion, resultats, analyse)
