# Data Card — Projet 7, Surveillance agricole par télédétection

Ce document décrit les données utilisées par le pipeline : sources, licences, volumes,
biais connus et prétraitements. À lire avant toute utilisation des résultats du modèle.

> **Historique** : ce projet utilisait initialement un jeu de données Kaggle multi-pays
> (2008-2013, France/Inde/Brésil/Tunisie) avec un NDVI simulé par bruit aléatoire. Il a été
> remplacé le 2026-11-29 par le jeu de données décrit ci-dessous, pour obtenir un pipeline
> **entièrement réel, de bout en bout** : rendement, météo et NDVI sont maintenant tous les
> trois collectés via de vrais appels aux API externes (USDA NASS, NASA POWER, Google Earth
> Engine) — validé par exécution réelle, pas seulement par le code.

## 1. Sources

| Modalité | Source | Méthode de collecte | Licence / accès | Statut |
|---|---|---|---|---|
| Rendement du maïs par comté | [USDA NASS QuickStats](https://quickstats.nass.usda.gov/) (API publique, `commodity_desc=CORN`, `agg_level_desc=COUNTY`, `state_alpha=IA`) | Appel API avec clé personnelle gratuite (`NASS_KEY`) | Domaine public (USDA, gouvernement américain) | **Collecté réellement et validé** : 273 lignes brutes, 2019-2021 |
| Météo | [NASA POWER](https://power.larc.nasa.gov/) (API `temporal/daily/point`) | Appel API gratuit, sans authentification, un seul point représentatif de l'Iowa (voir §2) | Domaine public (NASA) | **Collecté réellement et validé** |
| Végétation (NDVI) | [Sentinel-2 L2A](https://sentinels.copernicus.eu/) via **Google Earth Engine** (`COPERNICUS/S2_SR_HARMONIZED`), masqué par culture via `USDA/NASS/CDL`, masqué nuages via la bande `SCL` | Script Earth Engine (`reduceRegions` par comté, par mois, avril-octobre, `scale=10`) | Sentinel-2 : libre et gratuit (Copernicus) ; Earth Engine : accès gratuit pour usage non commercial/recherche (projet Google Cloud enregistré, compte de service avec rôle "Éditeur de ressources Earth Engine") | **Collecté réellement et validé** : 297 lignes, 99 comtés × 3 années |

## 2. Périmètre (configuration actuelle)

- **Zone** : comtés de l'Iowa (États-Unis), État identifié par `STATEFP=19`.
- **Période** : 2019, 2020, 2021 (3 années) — choisie car postérieure au lancement de
  Sentinel-2 (2015), contrairement à l'ancien jeu de données 2008-2013.
- **Culture** : maïs (corn) uniquement — **une seule culture**, contrairement à l'ancien jeu de
  données qui en comportait 9. Conséquence importante documentée en §4 et dans
  `docs/partie_B_fusion.md` (§B.2.5).
- **Granularité du NDVI** : moyenne mensuelle (avril à octobre), masquée aux seuls pixels de
  maïs (couche `USDA/NASS/CDL`, code 1) et aux pixels non nuageux (bande `SCL`).
- **Granularité de la météo** : **un seul point représentatif de l'Iowa** (lat=41.6, lon=-93.6,
  zone de Des Moines), **identique pour tous les comtés d'une même année** — simplification
  assumée (voir §4), pas une vraie granularité par comté.
- **Volume final (après nettoyage/alignement)** : 267 lignes, 99 comtés, découpage par comté
  train/val/test = 184/42/41 lignes (69/15/15 comtés).

## 3. Deux problèmes réels détectés en exploitant les vraies données

### 3.1 Pseudo-comté agrégé USDA NASS

L'API renvoie une ligne `"OTHER (COMBINED) COUNTIES"` (fips `19998`) : NASS y regroupe
plusieurs petits comtés dont les chiffres individuels sont supprimés pour confidentialité
statistique. Ce n'est **pas** un vrai comté géographique (aucune géométrie correspondante, donc
aucun NDVI possible). Détecté et filtré explicitement dans `src/preprocessing/clean_yield.py`
(6 lignes retirées sur 273, avec log dédié), plutôt que de le laisser échouer silencieusement
à la jointure.

### 3.2 ⚠️ Anomalie NDVI non totalement résolue : comtés avec des valeurs identiques

Environ **45 à 48%** des lignes du dataset fusionné final partagent des valeurs NDVI
**strictement identiques** (jusqu'au 15ᵉ chiffre après la virgule) avec un ou plusieurs autres
comtés, la même année — reproductible à l'identique sur deux collectes indépendantes.

**Diagnostic mené** :
- Hypothèse testée et **écartée** : petit échantillon de pixels. Vérifié directement sur Earth
  Engine (`corn.reduceRegion(ee.Reducer.sum(), ...)`) : les comtés concernés ont chacun entre
  770 000 et 930 000 pixels de maïs distincts — largement suffisant, ce n'est pas un problème
  de taille d'échantillon.
- Un premier correctif (ajout explicite de `scale=10` dans `reduceRegions`, l'échelle par
  défaut n'étant pas garantie cohérente entre les bandes Sentinel-2 à 10m et le masque
  `USDA/NASS/CDL` à 30m) a été appliqué mais **n'a pas changé le résultat** — la cause exacte
  reste donc non élucidée dans le temps imparti.
- Hypothèses restantes non vérifiées : artefact de `reduceRegions` sur des géométries de
  comtés adjacents (chevauchement/imprécision de polygones TIGER), ou dégénérescence du
  composite médian Sentinel-2 quand une large zone partage la même scène satellite valide un
  mois donné.

**Ce point n'est pas caché** : un test de qualité dédié
(`tests/test_quality.py::test_no_excessive_identical_ndvi_across_counties`) mesure ce taux à
chaque exécution du pipeline et échoue si l'anomalie s'aggrave (seuil fixé à 0,55, au-dessus de
la mesure actuelle de 0,48, pour détecter une dégradation plutôt que la masquer). **À
investiguer plus avant avant tout entraînement réel en Tâche 4** — en l'état, ce phénomène
pourrait biaiser une architecture qui apprendrait à distinguer les comtés uniquement par NDVI.

## 4. Biais et limites connus

- **Une seule culture (maïs)** : il n'y a plus de variable "culture" permettant de comparer des
  comportements agronomiques différents. L'ancien argument central de la Partie B (la culture
  explique 85,7% de la variance du rendement) ne s'applique plus à ce nouveau dataset.
  **Remplacé par une analyse refaite sur les vraies données** (`docs/partie_B_fusion.md`,
  §B.2.5) : le **comté** explique mesurément **45,1%** de la variance du rendement (ANOVA, η²),
  confirmant empiriquement le choix de conditionner l'architecture de fusion sur le comté.
- **L'année explique aussi 30,1% de la variance** (ANOVA) : le rendement moyen chute nettement
  en 2020 (175,0 bu/acre contre 194,3 en 2019 et 200,3 en 2021) — cohérent avec le *derecho*
  (tempête de vent violente) qui a frappé l'Iowa en août 2020 et endommagé une large part des
  cultures de maïs de l'État, un événement réel et documenté. **Les deux variables météo
  actuelles (température et pluie moyennes annuelles) ne capturent pas ce choc** (corrélations
  marginales avec le rendement : r=+0,07 et r=+0,18 seulement) — limite réelle de la
  granularité météo actuelle.
- **NDVI de fin de saison plus informatif que le NDVI précoce** : corrélation avec le rendement
  quasi nulle en avril-juillet (|r|<0,09), mais r=+0,34 en septembre et r=+0,25 en octobre —
  cohérent avec la physiologie du maïs (le NDVI proche de la maturité reflète mieux le
  potentiel de rendement final que le NDVI de la phase de levée/croissance).
- **Météo non différenciée par comté** : un seul point météo (centre approximatif de l'Iowa)
  est réutilisé pour tous les comtés d'une même année. En réalité, la pluie et la température
  varient d'un comté à l'autre au sein de l'Iowa — simplification volontaire pour éviter une
  dépendance supplémentaire à Earth Engine (récupération des centroïdes de comté) uniquement
  pour la météo.
- **Seulement 3 années** (2019-2021) : volume temporel limité, qui a motivé le choix d'un
  découpage train/val/test **par comté** plutôt que par année (voir
  `src/preprocessing/split.py`) — chaque comté n'apparaît que dans un seul des trois ensembles.
- **NDVI manquant par mois/comté** : 13 à 22% de valeurs manquantes selon le mois (couverture
  nuageuse) — sous le seuil de tolérance configuré, géré explicitement plutôt qu'un rejet
  silencieux.
- **Anomalie NDVI non résolue** : voir §3.2.

## 5. Prétraitements appliqués

1. Filtrage des pseudo-comtés agrégés NASS (§3.1), suppression des doublons exacts (`fips`,
   `year`) et des lignes avec valeurs manquantes (`src/preprocessing/clean_yield.py`).
2. Jointure rendement + NDVI sur (`fips`, `year`), puis jointure météo sur `year` seul
   (`src/alignment/align.py`), avec comptage explicite des clés perdues de chaque côté.
3. Découpage train/val/test **par comté** (jamais par ligne au hasard ni par année vu le faible
   nombre d'années disponibles), normalisation calculée sur le train uniquement
   (`src/preprocessing/split.py`).
4. Validation de schéma (Pandera) à chaque étape brute (`src/validation/schemas.py`).

## 6. Comment reproduire la collecte réelle

Nécessite : une clé USDA NASS (`NASS_KEY`, gratuite, https://quickstats.nass.usda.gov/api) et
un compte de service Google Earth Engine (projet Google Cloud + API Earth Engine activée +
rôle IAM "Éditeur de ressources Earth Engine (bêta)" accordé au compte de service — voir
`README.md` pour la procédure complète pas à pas). Une fois `.env` renseigné et
`yield.source`/`ndvi.source` basculés sur `real` dans `configs/params.yaml`, `make pipeline`
reconstruit tout depuis les sources.

## 7. Données personnelles (Tâche 6, Partie E)

**Constat** : aucune des trois modalités utilisées (rendement agricole agrégé par comté,
météo agrégée par État, NDVI par pixel/comté) ne constitue une **donnée personnelle**, ni au
sens de la loi tunisienne n°2004-63 (relative à la protection des données à caractère
personnel) ni au sens du RGPD (art. 4(1)) : aucune de ces valeurs ne se rapporte, directement
ou indirectement, à une personne physique identifiée ou identifiable. Les comtés sont des
unités administratives géographiques, pas des individus ; le rendement est un indicateur
agricole agrégé par l'USDA, pas une donnée attribuable à un exploitant nommé.

| Critère | Loi tunisienne n°2004-63 | RGPD (UE) | Application à ce projet |
|---|---|---|---|
| Définition de la donnée personnelle | Toute information, quelle que soit sa nature, se rapportant à une personne physique identifiée ou identifiable (art. 4) | Identique dans l'esprit (art. 4(1)) : identification directe ou indirecte | Aucune donnée du projet ne remplit ce critère |
| Base légale de traitement exigée | Consentement ou autorisation de l'Instance Nationale de Protection des Données Personnelles (INPDP) pour tout traitement de données personnelles | Un des 6 fondements de l'art. 6 (consentement, intérêt légitime, etc.) | Non applicable — pas de traitement de données personnelles |
| Durée de conservation | Limitée à la finalité du traitement (art. 4) | Principe de limitation de la conservation (art. 5(1)(e)) | Sans objet ici ; les données brutes (USDA/NASA/GEE) sont des statistiques publiques, conservées sans limite de durée (comme toute donnée de recherche non personnelle) |
| Minimisation | Collecte limitée à la finalité (art. 4) | Principe de minimisation (art. 5(1)(c)) | Respecté par construction : seules les 3 modalités nécessaires à la régression sont collectées, aucune donnée nominative d'exploitant n'est demandée ni stockée |

**Conséquence pratique** : ni l'INPDP (Tunisie) ni une analyse d'impact RGPD (DPIA) ne
s'appliquent à ce projet dans sa forme actuelle. Ce constat devrait être **reconfirmé** si le
projet évoluait vers une collecte de données nominatives (ex. identité d'un exploitant
agricole, coordonnées bancaires pour un usage d'assurance réel) — scénario hors du périmètre
étudiant actuel, mais mentionné ici par anticipation (voir "Risques liés au déploiement",
`docs/MODEL_CARD.md`).

## 8. À vérifier par l'utilisateur avant toute diffusion publique

- Conditions d'utilisation exactes de Google Earth Engine pour un usage au-delà du cadre
  pédagogique (quotas, limites de calcul).
- Validité de la clé USDA NASS et des quotas d'appel API.
- **Investiguer l'anomalie NDVI du §3.2 avant tout entraînement réel** (Tâche 4).
