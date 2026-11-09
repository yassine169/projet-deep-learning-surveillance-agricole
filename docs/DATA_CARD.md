# Data Card — Projet 7, Surveillance agricole par télédétection

Ce document décrit les données utilisées par le pipeline : sources, licences, volumes,
biais connus et prétraitements. À lire avant toute utilisation des résultats du modèle.

## 1. Sources

| Modalité | Source | Méthode de collecte | Licence / accès | Statut |
|---|---|---|---|---|
| Rendement agricole | Kaggle — [Crop Yield Prediction Dataset](https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset) (`patelris/crop-yield-prediction-dataset`) | Téléchargement via API Kaggle (ou manuel), CSV statique | Licence Kaggle du jeu de données — **à vérifier sur la page du dataset avant toute réutilisation hors cadre pédagogique** | Instantané versionné (`dvc add`), 28 242 lignes brutes |
| Météo | [NASA POWER](https://power.larc.nasa.gov/) (API `temporal/daily/point`) | Appel API gratuit, sans authentification, par (latitude, longitude, année) | Domaine public (NASA), usage libre — [conditions d'utilisation NASA POWER](https://power.larc.nasa.gov/docs/) | Collecté réellement, 24 lignes (4 pays × 6 ans) |
| Végétation (NDVI) | **Simulé par défaut** (bruit gaussien, voir §3) ; **réel disponible** via [Microsoft Planetary Computer](https://planetarycomputer.microsoft.com/) (catalogue STAC public, collection `sentinel-2-l2a`) | Simulation locale (seedée) OU recherche STAC + lecture de bandes Sentinel-2 (B04/B08/SCL) | Sentinel-2 : [Copernicus - libre et gratuit](https://sentinels.copernicus.eu/) ; Planetary Computer : accès public, clé optionnelle | Simulé par défaut (24 lignes) ; collecte réelle implémentée et testée (voir §3) mais inutilisable sur la période actuelle du projet |

## 2. Volumes (après fusion, configuration actuelle)

- **1 427 lignes** dans le dataset final fusionné (`data/interim/merged.csv`).
- **4 pays** : France, India, Brazil, Tunisia (sur 101 pays disponibles dans le Kaggle brut).
- **6 années** : 2008 à 2013.
- **9 cultures** (crop) par pays/année en moyenne.
- Après découpage : train = 943 lignes (2008-2011), val = 242 lignes (2012), test = 242
  lignes (2013).

## 3. ⚠️ NDVI simulé — à ne JAMAIS présenter comme une donnée réelle

Le NDVI par défaut (`ndvi.source: simulated` dans `configs/params.yaml`) est un **bruit
aléatoire** (loi normale, moyenne 0.55, écart-type 0.08, borné à [0.2, 0.9], seedé pour la
reproductibilité). Ce n'est PAS une mesure satellite. Un avertissement explicite est loggé à
chaque génération (`src/ingestion/ingest_ndvi.py`).

**La collecte réelle a été implémentée et testée avec succès** (Sentinel-2 L2A via Planetary
Computer/STAC, filtrage des nuages via la bande SCL) : un NDVI réel de **0.406** a été obtenu
pour la France en septembre 2022 (0% de nuages). **Mais Sentinel-2A n'a été lancé qu'en juin
2015** : il n'existe physiquement aucune image Sentinel-2 pour les années actuelles du projet
(2008-2013). Le code réel reste disponible et activable (`ndvi.source: real`) pour une
extension future du projet à des années ≥ 2015.

## 4. Biais et limites connus

- **Couverture géographique très restreinte** : 4 pays sur 101 disponibles dans le Kaggle
  brut, choisis dans le notebook Tâche 2 pour limiter les appels à l'API météo. Les
  conclusions du modèle ne généralisent pas à d'autres climats/régions.
- **Granularité grossière** : un seul point météo par pays et par année (pas de variation
  intra-pays, pas de série temporelle journalière conservée). En conditions réelles, images
  satellite et capteurs IoT seraient mesurés à l'échelle d'une parcelle et au jour le jour
  (point de vigilance déjà identifié en Tâche 1).
- **Quasi-doublons dans le Kaggle brut** : un même triplet (pays, année, culture) apparaît
  jusqu'à **19 fois** avec des valeurs très proches mais non identiques (0 doublon exact).
  Cause probable : agrégations régionales multiples pour un même pays/année/culture dans le
  dataset source. **Implication critique** : tout découpage train/test aléatoire ligne à ligne
  provoquerait une fuite de données sévère — corrigé par un découpage strict par année
  (`src/preprocessing/split.py`).
- **Bug de perte de clé silencieuse, découvert et corrigé** : la configuration initiale
  (héritée du notebook Tâche 2) incluait "United States of America" dans les coordonnées
  météo, alors que ce pays n'existe sous aucune forme dans la colonne `Area` du Kaggle. Il
  disparaissait donc silencieusement lors de la fusion, sans aucun message. Corrigé : retiré
  de `configs/params.yaml`, et un contrôle explicite (`src/ingestion/ingest_yield.py`,
  `src/alignment/align.py`) logge désormais toute clé configurée sans correspondance, pour
  qu'un cas similaire ne puisse plus passer inaperçu.
- **Corrélations linéaires quasi nulles** entre les variables continues (météo, pesticides,
  NDVI simulé) et le rendement (`yield_hg_ha`) : toutes `|r| < 0.04` sur le dataset actuel.
  Attendu pour le NDVI (bruit pur par construction) ; pour la météo, cohérent avec une
  granularité pays/année trop grossière pour capter un signal agronomique fin. La variable
  `crop` (catégorielle) est probablement le vrai levier de variance — quantifié dans
  `docs/partie_B_fusion.md` (§B.2).
- **Deux sources météo partiellement redondantes** : `rainfall_mm_kaggle`/`avg_temp_kaggle`
  (déjà présentes dans le Kaggle) coexistent avec `rainfall_mm_nasa`/`avg_temp_nasa` (NASA
  POWER, collectées indépendamment). Corrélation Kaggle↔NASA : température r≈0.69, pluie
  r≈0.76 — cohérentes mais pas identiques (méthodes de mesure/agrégation différentes).

## 5. Prétraitements appliqués

1. Renommage de colonnes, suppression des doublons exacts et valeurs manquantes
   (`src/preprocessing/clean_yield.py`).
2. Filtrage aux pays réellement couverts par les 3 modalités.
3. Jointure sur (`country`, `year`) avec comptage explicite des clés perdues de chaque côté
   (`src/alignment/align.py`).
4. Découpage train/val/test **par année** (jamais aléatoire), normalisation calculée sur le
   train uniquement (`src/preprocessing/split.py`).
5. Validation de schéma (Pandera) à chaque étape brute (`src/validation/schemas.py`).

## 6. À vérifier par l'utilisateur avant toute diffusion publique

- Licence exacte du dataset Kaggle (conditions de réutilisation, attribution éventuelle).
- Conditions d'utilisation NASA POWER et Copernicus/Planetary Computer pour un usage au-delà
  du cadre pédagogique.
- Si le NDVI réel est activé : respecter les quotas/CGU de Microsoft Planetary Computer.
