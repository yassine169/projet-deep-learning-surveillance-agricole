# Synthèse finale — Tâche 3

## (a) Exigence du PDF → fichier qui la satisfait → statut réel

Statuts : ✅ fait et testé · 🟡 fait mais non testé (ou testé partiellement) · ❌ non fait.

### Partie A — DataOps

| Exigence | Fichier(s) | Statut |
|---|---|---|
| Automatisation (commande unique) | `dvc.yaml`, `Makefile` (`make pipeline`) | ✅ |
| Modularité (une étape = un script) | `src/{ingestion,validation,preprocessing,alignment}/` | ✅ |
| Reproductibilité (graines, config externalisée) | `configs/params.yaml`, `src/common/seeding.py` | ✅ |
| Versionnement données (DVC, pas Git) | `.dvc/`, `dvc.yaml`, `data/raw/yield_df.csv.dvc` | ✅ |
| Qualité continue (tests qui arrêtent le pipeline) | `src/validation/`, stage `test` dans `dvc.yaml` | ✅ |
| Observabilité (logs, stats, traçabilité) | `logs/*.log`, `reports/*.json`, `docs/DATA_CARD.md` | ✅ |
| Intégration continue | `.github/workflows/ci.yml` | 🟡 (logique validée par simulation réelle ; exécution GitHub Actions elle-même à confirmer au premier push, pas d'accès à github.com depuis cet environnement) |
| Schéma/types par modalité | `src/validation/schemas.py` | ✅ |
| Seuils manquants/doublons/aberrants | `tests/test_quality.py` | ✅ |
| Cohérence inter-modalités | `src/alignment/align.py`, `tests/test_coherence.py` | ✅ |
| Absence de fuite train/val/test | `src/preprocessing/split.py`, `tests/test_leakage.py` | ✅ |
| Bonus — Docker | `Dockerfile`, `.dockerignore` | ✅ (build + run réellement exécutés) |
| Bonus — Rapport qualité HTML | `scripts/build_quality_report.py` | ✅ |
| Bonus — Détection de dérive | `scripts/detect_drift.py` | ✅ (exemple réel : dérive NDVI détectée) |
| Bonus — Collecte planifiée | `.github/workflows/ci.yml` (`schedule: cron`) | 🟡 (même limite que la CI ci-dessus) |
| Bonus — Dashboard de suivi | `app/dashboard.py` | ✅ (démarré réellement, HTTP 200) |

### Partie B — Fusion

| Exigence | Fichier(s) | Statut |
|---|---|---|
| Étude bibliographique + tableau comparatif | `docs/partie_B_fusion.md` §B.1 | ✅ |
| Choix argumenté sur les données réelles | `docs/partie_B_fusion.md` §B.2 | ✅ (chiffres recalculés, pas extrapolés) |
| Schéma d'architecture | `docs/figures/architecture_fusion.png` | ✅ |
| Équations + pseudo-algorithme | `docs/partie_B_fusion.md` §B.3 | ✅ |
| Fonction de perte | `docs/partie_B_fusion.md` §B.3.4 | ✅ (décrite ; pas encore implémentée en entraînement réel) |
| Traitement modalités manquantes/déséquilibre | `docs/partie_B_fusion.md` §B.3.5, `src/fusion/fusion_module.py` (masques) | ✅ |
| Baselines de comparaison | `docs/partie_B_fusion.md` §B.3.6 | 🟡 (décrites et justifiées, **pas encore implémentées/entraînées** — prévu Tâche 4) |
| Protocole d'évaluation | `docs/partie_B_fusion.md` §B.3.7 | 🟡 (décrit, pas encore exécuté — aucun entraînement réel n'a eu lieu) |
| Intégration au pipeline | `docs/partie_B_fusion.md` §B.3.8, stages commentés dans `dvc.yaml` | ✅ (plan concret, pas encore actif) |
| Bonus — Prototype PyTorch | `src/fusion/fusion_module.py`, `tests/test_fusion_module.py` | ✅ (passe avant réelle, 4 tests) |

### Livrables transverses

| Exigence | Fichier(s) | Statut |
|---|---|---|
| Dépôt Git + tag `task3` | ce dépôt | ✅ (tag pose a la fin de cette synthese) |
| README (installation, données, exécution) | `README.md` | ✅ |
| Rapport PDF (10-15 pages) | `docs/rapport/rapport.pdf` | ✅ (10 pages) |
| Démonstration (5-10 min) | `docs/plan_demo.md` | ✅ (script prêt, à répéter avant l'oral) |

## (b) À vérifier ou compléter par l'utilisateur

- **Licence du dataset Kaggle** (`patelris/crop-yield-prediction-dataset`) : vérifier les
  conditions de réutilisation sur la page Kaggle avant toute diffusion au-delà du cadre
  pédagogique.
- **Identifiants Kaggle** (optionnels) : si vous voulez que `ingest_yield` puisse
  retélécharger automatiquement le CSV, renseignez `KAGGLE_USERNAME`/`KAGGLE_KEY` dans un
  fichier `.env` (copié depuis `.env.example`, jamais commité).
- **Stockage DVC distant** : actuellement un simple dossier local (`dvc_remote_local/`),
  pratique pour ce projet mais **pas partagé entre machines**. Si le binôme travaille sur deux
  PC différents, il faudra soit synchroniser ce dossier manuellement, soit migrer vers un
  remote partagé (Google Drive, dossier réseau...) — voir le README pour la commande.
- **Exécution réelle de la CI GitHub Actions** : le workflow a été validé par simulation dans
  cet environnement (pas d'accès à github.com ici), mais jamais exécuté par GitHub lui-même.
  Vérifiez l'onglet "Actions" après le premier `git push`.
- **Comptes/quotas Planetary Computer** : si vous activez `ndvi.source: real` sur des années
  ≥2015, vérifiez les conditions d'utilisation / quotas de Microsoft Planetary Computer pour
  un usage intensif.
- **Smart App Control** : les versions de `pydantic-core`/`rasterio` sont épinglées pour
  contourner ce blocage sur cette machine précise. Si vous installez le projet ailleurs et que
  ça fonctionne sans ce problème, ces pins restent compatibles (pas besoin d'y toucher).

## (c) Risques et limites à connaître avant la soutenance

- **NDVI simulé** : toutes les conclusions impliquant le NDVI dans ce projet reposent sur une
  donnée simulée (bruit aléatoire), jamais une vraie mesure satellite. À rappeler
  explicitement si on vous pose la question — ne jamais le présenter comme réel.
- **Volume de données très restreint** : 4 pays, 6 années, 943 lignes d'entraînement. Les
  résultats (une fois un modèle entraîné en Tâche 4) ne généraliseront probablement pas
  au-delà de ce périmètre.
- **Granularité grossière** : météo agrégée par pays/année, pas de variation intra-pays ni de
  série journalière conservée — une vraie limite si le jury demande une analyse plus fine.
- **Aucun entraînement réel n'a encore eu lieu** : le prototype de fusion (bonus B.4) exécute
  une passe avant avec des poids aléatoires, pas un modèle entraîné. Ne pas présenter les
  valeurs de sortie du prototype comme des prédictions pertinentes.
- **CI non exécutée par GitHub** (voir §b) : à vérifier au premier push avant de l'affirmer
  comme "fonctionnelle" en conditions réelles.
- **DVC remote local, non partagé** : fonctionne parfaitement en solo sur cette machine, mais
  ce n'est pas encore une solution multi-utilisateurs/multi-machines robuste.
