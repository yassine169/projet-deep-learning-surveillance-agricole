# Projet 7 — Surveillance agricole par télédétection

Prédiction du rendement agricole à partir de trois sources multimodales : rendement
tabulaire (Kaggle), météo (NASA POWER) et végétation (NDVI Sentinel-2, simulé par défaut,
collecte réelle possible via Planetary Computer). Projet ING5 Data Science & IA — Module
Deep Learning, Khedimi Yassine & Riahi Fedi.

Ce dépôt contient la **Tâche 3** : pipeline DataOps automatisé/testé/versionné (Partie A) et
étude + architecture de fusion multimodale (Partie B). Voir `docs/` pour le détail de chaque
partie, `docs/explications.md` pour le journal de bord étape par étape, et
`docs/glossaire.md` pour les définitions des termes DataOps.

## Installation

Le projet utilise un environnement virtuel dédié (ne jamais installer les dépendances dans
le Python système).

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt      # Windows
# source .venv/bin/activate && pip install -r requirements.txt   # Linux/Mac
```

> **Note Windows (Smart App Control)** : si ta machine a le "Contrôle intelligent des
> applications" activé (fréquent sur les PC d'école/entreprise récents), certaines versions
> très récentes de `pydantic-core` et `rasterio` peuvent être bloquées au chargement
> (`DLL load failed ... stratégie de contrôle d'application`). `requirements.txt` fixe déjà
> des versions qui fonctionnent avec cette protection activée — voir
> `docs/justification_outils.md` pour le diagnostic complet si le problème persiste.

Copier `.env.example` en `.env` et renseigner les éventuels tokens (Kaggle, Planetary
Computer) — ce fichier n'est jamais versionné.

## Récupérer les données

Les données brutes/traitées sont suivies par **DVC**, pas par Git (jamais de CSV/images
lourds dans Git). Pour les récupérer :

```bash
git clone <url-du-depot>
cd "Deep_learning project"
dvc pull     # telecharge data/ depuis le remote DVC (voir configuration ci-dessous)
```

*(Cette section sera complétée à l'étape 8 du plan avec la configuration exacte du remote
DVC utilisé par ce projet.)*

## Exécuter le pipeline

```bash
make pipeline      # equivalent a : .venv/Scripts/python -m dvc repro
make test          # pytest
make lint          # ruff
```

*(Section en cours de construction — `dvc.yaml` n'est pas encore écrit, voir l'état
d'avancement ci-dessous.)*

## Structure du dépôt

```
configs/        parametres externalises (params.yaml) — aucun chemin/seuil code en dur ailleurs
data/           raw/ interim/ processed/ — suivi par DVC, ignore par Git
src/
  common/       config, logging, graines aleatoires, rapports de stats partages
  ingestion/    un module par modalite (rendement, meteo, NDVI simule/reel)
  validation/   schemas et controles qualite (Pandera)
  preprocessing/ nettoyage, decoupage train/val/test sans fuite
  alignment/    jointure des modalites par cle (country, year)
  fusion/       module de fusion multimodale (Partie B)
tests/          tests unitaires + tests de qualite des donnees
docs/           rapport, data card, glossaire, justification des outils, journal d'etapes
reports/        statistiques et rapport qualite generes automatiquement (non versionnes)
scripts/        utilitaires (demo d'echec controle, detection de derive, rapport qualite)
app/            dashboard Streamlit de suivi du pipeline (bonus)
```

## État d'avancement (mis à jour à chaque étape)

| Étape du plan | Statut |
|---|---|
| 0. Init dépôt Git | Fait |
| 1. Arborescence + config externalisée | En cours |
| 2-19 | À venir |

Voir `docs/explications.md` pour le détail de ce qui a été fait et pourquoi, étape par étape.
