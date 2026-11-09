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
lourds dans Git). Le remote configuré pour ce projet est un simple **dossier local**
(`dvc_remote_local/`, à la racine du dépôt, ignoré par Git) — gratuit, sans compte à créer,
suffisant pour le volume de ce projet. La configuration est versionnée dans `.dvc/config`,
donc `dvc pull` fonctionne directement après un clone :

```bash
git clone <url-du-depot>
cd "Deep_learning project"
dvc pull     # recupere data/ (raw/interim/processed) depuis dvc_remote_local/
```

> Pour pointer vers un autre stockage (Google Drive, S3, dossier réseau partagé...) :
> `dvc remote add -d localremote <nouvelle-url>` puis `dvc push`. Voir la doc DVC pour les
> URL Google Drive (`gdrive://...`, nécessite une authentification OAuth une seule fois).

Le fichier `data/raw/yield_df.csv` (export Kaggle statique) est versionné directement via
`dvc add` (fichier `.dvc` dédié) : il n'est pas re-téléchargé à chaque exécution du pipeline,
car nous n'avons pas configuré d'identifiants Kaggle dans cet environnement (voir
`.env.example`). Si tu as un compte Kaggle, place `KAGGLE_USERNAME`/`KAGGLE_KEY` dans `.env`
et supprime le fichier local : `src/ingestion/ingest_yield.py` le re-téléchargera
automatiquement.

## Exécuter le pipeline

```bash
make pipeline      # equivalent a : .venv/Scripts/python -m dvc repro
make test          # pytest (27 tests)
make lint          # ruff
```

`dvc repro` reconstruit tout le pipeline (ingestion → validation → nettoyage → alignement →
découpage → tests de qualité) **en une seule commande**, et ne rejoue que les étapes dont une
dépendance (code, données ou paramètre) a changé — vérifié concrètement : changer
`configs/params.yaml: split.train_years` ne relance que les étapes `split` et `test`, pas les
étapes d'ingestion/nettoyage/alignement en amont (voir `docs/explications.md`, étape 8).

```bash
.venv/Scripts/python -m dvc dag        # visualiser le graphe des etapes
.venv/Scripts/python -m dvc status     # voir ce qui serait rejoue
```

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
| 1. Arborescence + config externalisée | Fait |
| 2. Modules d'ingestion | Fait |
| 3. Validation des données brutes (Pandera) | Fait |
| 4. Nettoyage du rendement | Fait |
| 5. Alignement des modalités | Fait |
| 6. Découpage train/val/test sans fuite | Fait |
| 7. Tests de qualité (27 tests) + démo d'échec contrôlé | Fait |
| 8. DVC + orchestration (`dvc repro` en une commande) | Fait |
| 9. Intégration continue (GitHub Actions) | Fait |
| 10. Traçabilité (logs, rapports, data card) | Fait |
| 11. Anticiper la suite (fusion, MLflow) | Fait |
| 12. Justification des outils | Fait |
| 13. Bonus (Docker, rapport HTML, dérive, CI planifiée, dashboard) | Fait |
| 14-17. Partie B — étude et architecture de fusion (+ prototype PyTorch) | Fait |
| 18. Rapport PDF final (`docs/rapport/rapport.pdf`) | Fait |
| 19. Démo, glossaire, synthèse finale | Fait |

**Toutes les étapes du plan sont faites.** Voir `docs/explications.md` pour le détail complet
étape par étape (ce qui a été fait, pourquoi, et les bugs réellement rencontrés et corrigés
en cours de route), et `docs/synthese_finale.md` pour le bilan exigence → fichier → statut,
ce qu'il reste à vérifier côté utilisateur, et les limites connues du projet.

## Documents clés

- `docs/explications.md` — journal de bord complet, étape par étape
- `docs/DATA_CARD.md` — sources, licences, volumes, biais connus
- `docs/justification_outils.md` — pourquoi chaque outil a été choisi
- `docs/partie_B_fusion.md` — étude de fusion multimodale et architecture proposée
- `docs/rapport/rapport.pdf` — rapport final (10 pages)
- `docs/plan_demo.md` — script de démonstration orale
- `docs/glossaire.md` — vocabulaire DataOps/fusion en français simple
- `docs/synthese_finale.md` — bilan exigence → fichier → statut, actions restantes, limites
