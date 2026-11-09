<div class="title-page">
<h1>Tâche 3 — Automatisation DataOps du pipeline &amp; étude de la fusion de données multimodales</h1>
<h3>Projet 7 — Surveillance agricole par télédétection</h3>
<p><strong>Khedimi Yassine &amp; Riahi Fedi</strong> — ING5 Data Science &amp; IA, SESAME</p>
</div>

<div style="page-break-after: always;"></div>

## 1. Introduction et rappel du projet

Le projet 7 vise à prédire le rendement agricole (et, à terme, un niveau de stress hydrique)
à partir de données multimodales : rendement tabulaire historique, données météo et indice de
végétation satellite. La Tâche 1 a identifié les sources de collecte (Kaggle, NASA POWER,
Copernicus Sentinel-2) et l'architecture de deep learning envisagée (CNN pour l'image, réseau
dense/LSTM pour la météo, fusion des deux). La Tâche 2 a implémenté, dans un notebook unique,
la collecte et la fusion de ces trois sources, produisant un premier jeu de données propre
(1 427 lignes).

Ce notebook, bien que fonctionnel, ne respectait aucun des principes DataOps attendus pour la
suite du projet : aucune étape testée, aucun paramètre externalisé, aucune donnée versionnée,
aucune reproductibilité garantie. La **Tâche 3** a deux objectifs complémentaires, traités dans
ce rapport :

- **Partie A** : transformer ce notebook en un pipeline DataOps automatisé, testé, versionné
  et reproductible, qui servira de socle à toutes les tâches suivantes.
- **Partie B** : étudier les approches de fusion multimodale et proposer, sur la base des
  caractéristiques réelles et mesurées de nos données, une architecture précise et
  implémentable.

Tout au long de ce travail, nous avons privilégié la vérification réelle à l'affirmation : chaque
composant décrit dans ce rapport a été exécuté au moins une fois, et chaque limite connue est
signalée explicitement plutôt que dissimulée. Le détail chronologique complet (ce qui a été fait
et pourquoi, étape par étape, y compris les problèmes rencontrés et corrigés) est disponible dans
`docs/explications.md` ; ce rapport en présente la synthèse.

<div style="page-break-after: always;"></div>

## 2. Partie A — Architecture DataOps

### 2.1 Vue d'ensemble du pipeline

Le pipeline comprend 8 étapes orchestrées par DVC, chacune un module Python indépendant avec
des entrées/sorties explicites, paramétré intégralement par `configs/params.yaml` (aucun
chemin ni seuil codé en dur dans `src/`) :

![Pipeline DataOps](../figures/pipeline_dataops.png)

| Étape | Rôle |
|---|---|
| `ingest_yield` | Vérifie la présence du CSV Kaggle (versionné via `dvc add`, pas régénéré à chaque run) et la couverture des pays configurés |
| `ingest_weather` | Collecte NASA POWER (cache local, retry/backoff, gestion de la valeur sentinelle -999) |
| `ingest_ndvi` | NDVI simulé (défaut) ou collecte réelle Sentinel-2 via Planetary Computer/STAC |
| `validate_raw` | Schémas Pandera sur les 3 modalités brutes — arrête le pipeline si invalide |
| `clean_yield` | Renommage, dédoublonnage, filtrage aux pays configurés |
| `align` | Jointure (`country`, `year`) avec **comptage explicite** des clés perdues de chaque côté |
| `split` | Découpage train/val/test **par année** (jamais aléatoire), normalisation train-only |
| `test` | Exécute toute la suite pytest (31 tests) — le pipeline s'arrête sur tout échec qualité |

Une seule commande (`make pipeline`, équivalent à `python -m dvc repro`) reconstruit tout le
pipeline depuis les sources. Vérifié concrètement : relancer la commande immédiatement après
affiche *« Data and pipelines are up to date »* (idempotence réelle), et modifier un seul
paramètre (`split.train_years`) ne relance que les étapes `split` et `test`, laissant les
étapes d'ingestion/nettoyage/alignement en amont inchangées — exactement le comportement
incrémental attendu.

### 2.2 Un bug réel trouvé et corrigé par la construction de ce pipeline

Le notebook original de la Tâche 2 configurait `"United States of America"` parmi les pays à
collecter en météo/NDVI. Ce pays n'existe sous aucune forme dans la colonne `Area` du Kaggle :
lors de la jointure finale (`how="inner"`), il **disparaissait silencieusement**, sans aucun
message. En construisant le contrôle de cohérence inter-modalités demandé par l'énoncé
(`src/alignment/align.py` : comptage explicite des clés perdues de chaque côté de la jointure),
ce bug est devenu visible et a pu être corrigé à la source (retiré de la configuration, avec un
test de non-régression dédié — `tests/test_coherence.py`, qui simule un pays fictif absent
d'une modalité et vérifie qu'il est bien signalé, jamais perdu sans trace).

### 2.3 Outils retenus et justification (résumé)

| Besoin | Outil | Justification (résumé) |
|---|---|---|
| Versionnement des données | DVC + remote local | Gratuit, pas de compte cloud, suffisant pour le volume du projet |
| Orchestration | `dvc.yaml` + `Makefile` | Dépendances entre étapes, cache, rejoue seulement ce qui a changé ; un seul outil pour versionnement et orchestration |
| Validation | Pandera + pytest | API simple, proche de pandas, imposé par l'énoncé |
| Configuration | YAML + petit loader Python | Hydra/OmegaConf disproportionnés pour un seul fichier d'une trentaine de clés |
| CI | GitHub Actions | Gratuit, standard |
| Suivi d'expériences | MLflow (local, SQLite) | Prépare la Tâche 4 sans compte ni serveur à héberger |
| Rapport qualité | Script maison (Jinja2 + matplotlib) | Contrôle total du contenu, branché directement sur les JSON déjà produits |
| PDF | `xhtml2pdf` (ce document) | Pur Python, pas de dépendance système (pandoc/weasyprint indisponibles proprement sur cette machine) |

Le détail complet, incluant les alternatives écartées et pourquoi, est dans
`docs/justification_outils.md`. Ce document couvre aussi une contrainte technique réelle
rencontrée sur cette machine : **Windows Smart App Control** bloque certains binaires Python
compilés récents (`pydantic-core`, `rasterio`, et les scripts `.exe` générés par `pip` comme
`dvc.exe`) faute de réputation suffisante. Diagnostiqué précisément via les journaux
d'événements Windows (pas supposé), et contourné **sans désactiver aucune protection** : en
épinglant des versions légèrement antérieures déjà réputées, et en invoquant systématiquement
`python -m <module>` plutôt que les commandes nues.

### 2.4 Tests de qualité (le cœur de la Partie A)

31 tests pytest, répartis en 6 fichiers :

- **Schémas** (Pandera) : types et plages de valeurs par modalité ; vérifié que le contrôle
  détecte réellement une valeur injectée hors plage (pas seulement qu'il ne s'est jamais
  déclenché faute de cas de test).
- **Qualité** : absence de valeurs manquantes/doublons, plages plausibles, pays limités à ceux
  configurés.
- **Cohérence inter-modalités** : chaque ligne a bien ses 3 modalités ; test de non-régression
  direct du bug §2.2.
- **Absence de fuite train/val/test** : aucune année commune entre ensembles, normalisation
  vérifiée comme calculée sur le train seul, aucun triplet (pays, année, culture) partagé entre
  ensembles — un point critique sur ce dataset, où un même triplet peut apparaître jusqu'à 19
  fois avec des valeurs très proches (défaut connu du Kaggle "Crop Yield Prediction"), ce qui
  rendrait un découpage aléatoire ligne à ligne dangereux.
- **Tests unitaires** : fonctions isolées (filtrage de la valeur sentinelle météo, graine NDVI
  indépendante de l'ordre d'itération, nettoyage).
- **Prototype de fusion** (bonus B.4, voir §4.4) : formes, masque de modalité manquante,
  absence de NaN.

Un test volontairement « cassable » (`tests/test_demo_volontairement_cassable.py`, activable
par une variable d'environnement) et un script autonome
(`scripts/demo_echec_controle.py`) démontrent, pour l'oral, un **échec contrôlé réel** : ils
injectent un défaut dans une copie en mémoire des données et montrent que le contrôle qualité
l'attrape et arrête le traitement — sans jamais modifier les données réelles sur disque.

### 2.5 Intégration continue et bonus

`.github/workflows/ci.yml` installe les dépendances, exécute `ruff`, puis tout le pipeline sur
un échantillon réduit (16 lignes de rendement réelles, météo/NDVI limitées à 2 années — jamais
de gros volume réseau ni d'identifiants Kaggle requis en CI), avec un déclenchement
hebdomadaire planifié.

Tous les bonus DataOps proposés par l'énoncé ont été implémentés et testés réellement :

- **Docker** : image construite et exécutée (pipeline complet dans un conteneur Linux vierge,
  31/31 tests passés, vrais appels réseau NASA POWER).
- **Rapport de qualité HTML** (`reports/quality_report.html`) : généré automatiquement à
  chaque exécution, avec 4 figures (distributions, comparaison météo Kaggle/NASA).
- **Détection de dérive** (`scripts/detect_drift.py`) : test de Kolmogorov-Smirnov et écart de
  proportions entre deux versions d'un dataset. Exemple réel testé : comparaison entre le
  tout premier commit (sortie brute du notebook, bug §2.2 inclus) et le pipeline actuel —
  toutes les variables météo/rendement restent parfaitement stables (p=1.0), **sauf le NDVI où
  une dérive est bien détectée (p proche de 0)**, trace numérique exacte du bug corrigé.
- **Dashboard de suivi** (Streamlit, lecture seule) : volumes, taux de rejet, couverture de
  l'alignement, relance des tests à la demande, dernier rapport de dérive.

<div style="page-break-after: always;"></div>

## 3. État de l'art de la fusion multimodale

### 3.1 Les trois niveaux classiques

**Fusion précoce** : les représentations (ou données brutes) de chaque modalité sont
concaténées avant le modèle principal. Simple, mais suppose un alignement et une granularité
déjà comparables.

**Fusion tardive** : un modèle par modalité, puis combinaison des prédictions (vote, moyenne
pondérée, stacking). Modulaire et robuste aux modalités manquantes, mais perd les interactions
fines entre modalités.

**Fusion intermédiaire / hybride** : chaque modalité a son propre encodeur ; ce sont les
représentations latentes qui sont combinées au sein du réseau, entraîné de bout en bout.
Meilleur compromis pour capter des interactions non linéaires entre modalités.

### 3.2 Mécanismes et tableau comparatif

| Approche | Principe | Avantages | Limites | Conditions d'usage / réf. |
|---|---|---|---|---|
| Fusion précoce | Concatène les données brutes avant le modèle | Simple, peu de paramètres | Ne capture pas d'interaction riche | Modalités déjà homogènes [1] |
| Fusion tardive | Modèle par modalité, combinaison des décisions | Modulaire, robuste aux modalités manquantes | Perd les interactions fines | Modalités de maturités très différentes [1] |
| Intermédiaire — concaténation | Encodeurs séparés puis concaténation | Bon compromis par défaut | Pas d'interaction conditionnelle explicite | Peu de modalités, volume modeste |
| Intermédiaire — GMU/FiLM | Porte apprise (GMU) ou modulation conditionnelle (FiLM) | Pondère/conditionne dynamiquement, reste interprétable | Un peu plus de conception | Modalité parfois bruitée, ou variable catégorielle modulant une variable continue [4][5] |
| Intermédiaire — TFN/LMF | Produit tensoriel (complet ou factorisé) | Capture les interactions d'ordre 2/3 | TFN : explosion combinatoire ; LMF l'atténue | Volume suffisant pour estimer ces interactions [2][3] |
| Intermédiaire — attention croisée / transformers | Chaque modalité interroge les autres | Très expressif, état de l'art vision+texte | Demande beaucoup de données/calcul | Modalités riches en séquence/image, gros volumes [6][7] |
| Alignement contrastif (CLIP) | Rapproche les représentations de paires correspondantes | Excellent pour la recherche cross-modale | Pas conçu pour une régression supervisée directe | Pré-entraînement à grande échelle [8] |

### 3.3 Difficultés propres au multimodal

Hétérogénéité des représentations, alignement temporel/sémantique, modalités manquantes à
l'inférence, déséquilibre entre modalités (une modalité dominant l'apprentissage), coût de
calcul des mécanismes les plus expressifs, et interprétabilité décroissante avec la complexité
du mécanisme de fusion.

<div style="page-break-after: always;"></div>

## 4. Choix argumenté et architecture proposée

### 4.1 Caractéristiques mesurées de nos données

| Caractéristique | Valeur |
|---|---|
| Lignes (train / val / test) | 943 / 242 / 242 |
| Pays | 4 (Brazil, France, India, Tunisia) |
| Cultures | 9 |
| Dimension météo (continue) | 5 variables |
| Dimension NDVI (continue) | 1 variable, **simulée par défaut** |
| Valeurs manquantes | 0% |

### 4.2 La découverte clé : un paradoxe de Simpson

Une décomposition de variance du rendement (ANOVA, eta^2) montre que **la culture (`crop`)
explique à elle seule 85.7% de la variance** du rendement (99.5% avec `country`), alors que
`country` seul n'explique que 0.5% et que toutes les variables continues ont une corrélation
**marginale** quasi nulle avec le rendement (|r| < 0.04).

Une lecture rapide conclurait que la météo est inutile. Mais en calculant les corrélations
**à l'intérieur de chaque culture**, la pluie et la température redeviennent fortement
corrélées au rendement (ex. r=-0.99 pour Cassava, r=0.94 pour Sweet potatoes) — avec un signe
et une intensité qui **changent selon la culture**. La culture domine tellement l'échelle du
rendement qu'elle masquait, en vision globale, l'effet réel (et agronomiquement cohérent) de
la météo.

**Conséquence directe sur l'architecture** : il existe une vraie interaction *conditionnelle*
entre la culture (catégorielle) et la météo (continue) — argument concret et chiffré pour une
**modulation conditionnelle de type FiLM** plutôt qu'une simple concaténation statique.

### 4.3 Discussion des critères et recommandation

| Critère | Discussion |
|---|---|
| Nature des modalités | 2 continues de faible dimension (météo : 5, NDVI : 1) + 2 catégorielles (crop : 9, country : 4). Pas d'image/séquence dans le pipeline actuel. |
| Alignement | Déjà résolu par la Partie A (jointure stricte, comptage des pertes). |
| Interactions inter-modales | Fortes et conditionnelles (§4.2) — argument direct pour FiLM. |
| Modalités manquantes | Aucune actuellement, mais le NDVI réel (une fois activé) pourra manquer (nuages) — masque prévu dès maintenant. |
| Volume de données | Très modeste (943 lignes train) — trop peu pour un Transformer multimodal, qui sur-apprendrait. |
| Ressources de calcul | Pas de GPU garanti — encodeurs légers (MLP, embeddings), compatibles CPU. |
| Interprétabilité | FiLM et GMU restent lisibles (paramètres de modulation, valeur de porte). |

**Recommandation retenue** : fusion intermédiaire avec encodeurs légers par modalité,
embeddings catégoriels pour `crop`/`country`, modulation **FiLM** (justifiée par §4.2), porte
**GMU** sur la contribution du NDVI, et *modality dropout* à l'entraînement.
**L'attention croisée est explicitement jugée non justifiée en l'état** (volume trop faible,
pas de séquence/image réelle dans le pipeline actuel).

### 4.4 Architecture, équations et prototype

![Architecture de fusion](../figures/architecture_fusion.png)

Notations : `e_crop (dimension 8)`, `e_country (dimension 4)`, `h_meteo (dimension 16)`, `h_ndvi (dimension 8)`,
`m_meteo, m_ndvi dans {0,1}` (masques de présence).

```
c = [e_crop ; e_country]
(gamma_m, beta_m) = FiLM_meteo(c) ;  h_meteo' = gamma_m * h_meteo·m_meteo + beta_m
(gamma_n, beta_n) = FiLM_ndvi(c)  ;  h_ndvi'  = gamma_n * h_ndvi·m_ndvi  + beta_n
u = [h_meteo' ; h_ndvi']
g = sigmoid(W_g · u + b_g)         # porte GMU
z = [c ; g * u]
y_hat = Tete_MLP(z)
L = MSE(y_hat, y) + lambda * L_aux  (L_aux optionnelle, lambda=0 par defaut)
```

Un **prototype PyTorch réel** (`src/fusion/fusion_module.py`) implémente cette architecture et
exécute une vraie passe avant sur un vrai batch de `data/processed/train.csv` (32 lignes,
forme de sortie `(32,)`, aucun NaN — vérifié, pas supposé). 4 tests unitaires couvrent les
formes, le masque de modalité absente et l'absence de NaN.

**Baselines prévues pour la Tâche 4** : unimodal crop/country seuls (attendu déjà fort vu
§4.2), unimodal météo seule, unimodal NDVI seul, fusion simple par concaténation (sans
FiLM/GMU), fusion tardive, et Ridge/Random Forest sur toutes les variables.

**Protocole d'évaluation** : RMSE et R² sur le rendement, découpage train 2008-2011 / val 2012
/ test 2013 (jamais de split aléatoire, voir §2.4), ablations prévues (retirer le NDVI,
retirer la météo, remplacer FiLM/GMU par une concaténation simple, inspecter la valeur de la
porte `g` par culture).

<div style="page-break-after: always;"></div>

## 5. Plan d'intégration et prochaines étapes

- `src/fusion/` (squelette déjà en place) accueillera l'encodage complet des modalités et
  l'entraînement réel (actuellement : prototype de passe avant uniquement, pas d'entraînement).
- Des stages `fusion`/`train`/`evaluate` sont déjà esquissés (en commentaire) dans `dvc.yaml`,
  prêts à être activés dès que le code d'entraînement existera.
- `configs/params.yaml` sera étendu d'une section `fusion:` (dimensions d'embedding, taux de
  modality dropout, `lambda` de la perte auxiliaire) — cohérent avec le principe « aucun paramètre
  codé en dur » déjà appliqué en Partie A.
- Le suivi MLflow déjà préparé (`scripts/mlflow_demo.py`, backend SQLite local) enregistrera
  les vraies métriques d'entraînement dès que celui-ci existera.
- **Limite à lever en priorité si le projet est étendu** : le NDVI restera simulé tant que les
  années étudiées précèdent 2015 (Sentinel-2 n'existe pas avant). La collecte réelle est déjà
  implémentée et testée avec succès (NDVI=0.406 obtenu pour la France, septembre 2022) et
  prête à être activée (`ndvi.source: real`) si le projet est étendu à des années récentes.

## 6. Références

1. T. Baltrušaitis, C. Ahuja, L.-P. Morency, « Multimodal Machine Learning: A Survey and
   Taxonomy », IEEE TPAMI, 2019.
2. A. Zadeh et al., « Tensor Fusion Network for Multimodal Sentiment Analysis », EMNLP, 2017.
3. Z. Liu et al., « Efficient Low-rank Multimodal Fusion with Modality-Specific Factors »,
   ACL, 2018.
4. J. Arevalo et al., « Gated Multimodal Units for Information Fusion », ICLR Workshop, 2017.
5. E. Perez et al., « FiLM: Visual Reasoning with a General Conditioning Layer », AAAI, 2018.
6. Y.-H. H. Tsai et al., « Multimodal Transformer for Unaligned Multimodal Language
   Sequences », ACL, 2019.
7. A. Nagrani et al., « Attention Bottlenecks for Multimodal Fusion », NeurIPS, 2021.
8. A. Radford et al., « Learning Transferable Visual Models From Natural Language
   Supervision » (CLIP), ICML, 2021.
9. D. Kreuzberger, N. Kühl, S. Hirschl, « Machine Learning Operations (MLOps): Overview,
   Definition, and Architecture », IEEE Access, 2023.
10. Documentation officielle : DVC (dvc.org), Pandera, GitHub Actions, Planetary Computer.
