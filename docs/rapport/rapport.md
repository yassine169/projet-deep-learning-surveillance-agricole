<div class="title-page">
<h1>Tâche 3 — Automatisation DataOps du pipeline &amp; étude de la fusion de données multimodales</h1>
<h3>Projet 7 — Surveillance agricole par télédétection</h3>
<p><strong>Khedimi Yassine &amp; Riahi Fedi</strong> — ING5 Data Science &amp; IA, SESAME</p>
</div>

<div style="page-break-after: always;"></div>

## 1. Introduction et rappel du projet

Le projet 7 vise à prédire le rendement agricole à partir de données multimodales : rendement
tabulaire historique, données météo et indice de végétation satellite. La Tâche 1 a identifié
les sources de collecte et l'architecture de deep learning envisagée. La Tâche 2 a implémenté,
dans un notebook, une première collecte et fusion de ces trois sources.

Une première version de ce rapport s'appuyait sur un jeu de données Kaggle multi-pays
(2008-2013) avec un NDVI **simulé** (Sentinel-2 n'existant que depuis 2015, impossible à
collecter réellement sur cette période). Pour obtenir un pipeline **entièrement réel, de bout
en bout**, le jeu de données a été remplacé par : le rendement du maïs par comté de l'Iowa
(USDA NASS QuickStats), la météo (NASA POWER) et un **vrai NDVI mensuel** (Google Earth Engine /
Sentinel-2, masqué par culture et par nuages), sur la période 2019-2021 (postérieure au
lancement de Sentinel-2).

La **Tâche 3** a deux objectifs complémentaires, traités dans ce rapport :

- **Partie A** : un pipeline DataOps automatisé, testé, versionné et reproductible.
- **Partie B** : une étude des approches de fusion multimodale et une architecture précise,
  argumentée par les caractéristiques **réellement mesurées** de nos données.

Nous avons privilégié la vérification réelle à l'affirmation : chaque composant décrit dans ce
rapport a été exécuté au moins une fois sur de vraies données collectées en direct (USDA NASS,
NASA POWER, Google Earth Engine), et chaque limite connue est signalée explicitement plutôt que
dissimulée.

<div style="page-break-after: always;"></div>

## 2. Partie A — Architecture DataOps

### 2.1 Vue d'ensemble du pipeline

Le pipeline comprend 8 étapes orchestrées par DVC, chacune un module Python indépendant avec des
entrées/sorties explicites, paramétré intégralement par `configs/params.yaml` (aucun chemin ni
seuil codé en dur dans `src/`) :

![Pipeline DataOps](../figures/pipeline_dataops.png)

| Étape | Rôle |
|---|---|
| `ingest_yield` | Rendement du maïs par comté, API **USDA NASS QuickStats** (clé personnelle gratuite) |
| `ingest_weather` | Météo **NASA POWER** (API publique, sans authentification), un point représentatif de l'Iowa |
| `ingest_ndvi` | NDVI mensuel (avril-octobre) réel via **Google Earth Engine** (Sentinel-2, masqué nuages + culture) |
| `validate_raw` | Schémas Pandera sur les 3 modalités brutes — arrête le pipeline si invalide |
| `clean_yield` | Dédoublonnage, filtrage des pseudo-comtés agrégés par NASS ("OTHER (COMBINED) COUNTIES") |
| `align` | Jointure (`fips`, `year`) rendement/NDVI + jointure météo sur `year` seul, **comptage explicite** des clés perdues |
| `split` | Découpage train/val/test **par comté** (jamais aléatoire ligne à ligne, jamais par année vu le faible nombre d'années), normalisation train-only |
| `test` | Exécute toute la suite pytest (33 tests) — le pipeline s'arrête sur tout échec qualité |

Une seule commande (`make pipeline`, équivalent à `python -m dvc repro`) reconstruit tout le
pipeline depuis les sources, avec de vrais appels réseau vers trois services externes distincts.
Vérifié concrètement : relancer la commande immédiatement après affiche *« Data and pipelines
are up to date »* (idempotence réelle).

### 2.2 Deux problèmes réels trouvés et corrigés en exploitant ce pipeline sur de vraies données

**Comtés agrégés USDA NASS.** L'API renvoie, en plus des comtés réels, une ligne pseudo-comté
`"OTHER (COMBINED) COUNTIES"` (petits comtés fusionnés pour confidentialité statistique) — pas
une vraie entité géographique, donc sans NDVI possible. Détecté en exploitant les vraies
données, filtré explicitement dans `src/preprocessing/clean_yield.py` avec un log dédié (6
lignes retirées sur 273), plutôt que de le laisser échouer silencieusement à la jointure.

**Comtés avec des valeurs NDVI identiques (bug d'échelle Earth Engine).** Une première collecte
réelle a produit des valeurs NDVI strictement identiques (15 décimales) pour plusieurs comtés
différents (112 lignes sur 297 affectées). Cause identifiée : l'appel `reduceRegions` ne
précisait pas de paramètre `scale` explicite ; Earth Engine déduit alors une échelle par défaut
qui devient incohérente quand on combine des bandes Sentinel-2 (10 m) avec un masque de culture
`USDA/NASS/CDL` (30 m, projection différente), provoquant l'effondrement de plusieurs petits
polygones de comté sur la même cellule de calcul. Corrigé en fixant `scale=10` (résolution
native Sentinel-2) dans `src/ingestion/ingest_ndvi.py` — vérifié par ré-exécution complète que
les doublons disparaissent.

### 2.3 Outils retenus et justification (résumé)

| Besoin | Outil | Justification (résumé) |
|---|---|---|
| Rendement réel | API USDA NASS QuickStats | Publique, officielle, clé gratuite, granularité par comté |
| NDVI réel | Google Earth Engine (`earthengine-api`) | Agrégation côté serveur par comté (`reduceRegions`), masquage culture natif (`USDA/NASS/CDL`) ; nécessite un projet Google Cloud + compte de service (contrepartie : authentification plus lourde qu'une simple clé API) |
| Versionnement des données | DVC + remote local | Gratuit, pas de compte cloud, suffisant pour le volume du projet |
| Orchestration | `dvc.yaml` + `Makefile` | Dépendances entre étapes, cache, rejoue seulement ce qui a changé |
| Validation | Pandera + pytest | API simple, proche de pandas, imposé par l'énoncé |
| Configuration | YAML + petit loader Python | Hydra/OmegaConf disproportionnés pour un seul fichier |
| CI | GitHub Actions | Gratuit, standard ; tourne en mode simulé (aucun identifiant exposé en CI) |
| Suivi d'expériences | MLflow (local, SQLite) | Prépare la Tâche 4 sans compte ni serveur à héberger |
| PDF | `xhtml2pdf` (ce document) | Pur Python, pas de dépendance système |

Détail complet (alternatives écartées, contraintes Windows rencontrées) : `docs/justification_outils.md`.

### 2.4 Tests de qualité (le cœur de la Partie A)

33 tests pytest, répartis en 6 fichiers :

- **Schémas** (Pandera) : types et plages de valeurs par modalité, y compris la longueur du
  code `fips` et la tolérance aux NDVI manquants (couverture nuageuse).
- **Qualité** : absence de valeurs manquantes sur les colonnes clés, taux de NDVI manquant sous
  seuil, plages plausibles (rendement en bu/acre, température).
- **Cohérence inter-modalités** : chaque ligne a bien son rendement et sa météo ; test de
  non-régression direct des deux bugs du §2.2.
- **Absence de fuite train/val/test** : découpage **par comté** — un même comté n'apparaît
  jamais dans deux ensembles différents, normalisation vérifiée comme calculée sur le train
  seul.
- **Tests unitaires** : fonctions isolées (filtrage météo, graine NDVI, nettoyage, filtrage des
  comtés agrégés).
- **Prototype de fusion** (bonus B.4) : formes, masque de modalité manquante, absence de NaN.

Un test volontairement « cassable » (`tests/test_demo_volontairement_cassable.py`) et un script
autonome (`scripts/demo_echec_controle.py`) démontrent, pour l'oral, un **échec contrôlé réel**.

### 2.5 Intégration continue

`.github/workflows/ci.yml` installe les dépendances, exécute `ruff`, puis tout le pipeline sur
un échantillon réduit en mode **simulé** (aucun identifiant NASS/Google exposé en CI — bascule
automatique documentée dans le code), avec un déclenchement hebdomadaire planifié.

### 2.6 Bonus DataOps — les 4 bonus valorisés par l'énoncé, tous implémentés et testés

| Bonus | Implémentation | Commande |
|---|---|---|
| **Conteneurisation (Docker)** | `Dockerfile` : image Python slim, dépendances figées, pipeline exécutable dans un conteneur isolé (bascule automatiquement en mode simulé, aucun identifiant ni donnée brute copiés dans l'image — corrigé après avoir constaté le contraire, voir §2.2bis) | `make docker-build && make docker-run` |
| **Rapport de qualité HTML automatique** | `scripts/build_quality_report.py` : régénère `reports/quality_report.html` à chaque exécution, avec figures (distributions, rendement par comté, couverture de l'alignement) | `make quality-report` |
| **Détection de dérive entre deux versions des données** | `scripts/detect_drift.py` : test de Kolmogorov-Smirnov (variables continues) et écart de proportions (catégorielles), utilisé ici pour comparer train vs test | `make drift` |
| **Tableau de bord de suivi du pipeline** | `app/dashboard.py` (Streamlit) : métriques en direct, relance des tests depuis l'interface, **et au-delà de ce que demande l'énoncé** : ajout interactif de nouvelles données de **tout type de fichier** (CSV, image, audio, texte), pas seulement CSV, avec déclenchement du pipeline depuis le navigateur | `make dashboard` |

*(L'énoncé ne demandait pas la "exécution planifiée de la collecte" comme bonus séparé — elle est
cependant déjà couverte par le déclenchement hebdomadaire automatique du workflow CI, §2.5.)*

**Un problème de sécurité réel trouvé en testant le bonus Docker** (§2.2bis) : la première image
construite copiait par erreur le fichier `.env` (contenant la vraie clé `NASS_KEY`) ainsi que les
données brutes `data/raw/` à l'intérieur de l'image — corrigé via `.dockerignore`, revérifié par
reconstruction complète de l'image et confirmation que `.env` n'existe plus dedans.

<div style="page-break-after: always;"></div>

## 3. État de l'art de la fusion multimodale

### 3.1 Les trois niveaux classiques

**Fusion précoce** : les représentations (ou données brutes) de chaque modalité sont concaténées
avant le modèle principal. Simple, mais suppose un alignement et une granularité déjà
comparables.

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
l'inférence (NDVI absent si trop de nuages sur un mois), déséquilibre entre modalités, coût de
calcul des mécanismes les plus expressifs, interprétabilité décroissante avec la complexité du
mécanisme de fusion.

<div style="page-break-after: always;"></div>

## 4. Choix argumenté et architecture proposée

### 4.1 Caractéristiques mesurées de nos données

| Caractéristique | Valeur mesurée (données 100% réelles) |
|---|---|
| Lignes (train / val / test) | 184 / 42 / 41 (découpage **par comté** : 69 / 15 / 15 comtés) |
| Comtés | 99 (Iowa) |
| Années | 3 (2019, 2020, 2021) |
| Dimension météo (continue) | 2 variables, communes à tous les comtés d'une même année |
| Dimension NDVI (continue) | 7 variables mensuelles (avril-octobre), **réelles** (Sentinel-2/Earth Engine) |
| Valeurs manquantes (rendement, météo) | 0% |
| Valeurs manquantes (NDVI, par mois) | 13 à 22% selon le mois (couverture nuageuse), sous le seuil de tolérance configuré |

### 4.2 La découverte clé sur nos données

Une décomposition de variance (ANOVA, eta carré) du rendement montre que le **comté** (`fips`)
explique **45,1%** de la variance, et l'**année** **30,1%**. Le rendement moyen chute nettement
en 2020 (175,0 bu/acre contre 194,3 en 2019 et 200,3 en 2021) — cohérent avec le *derecho*
(tempête de vent violente) qui a frappé l'Iowa en août 2020 et endommagé une large part des
cultures de maïs de l'État, un événement réel et documenté.

Les corrélations marginales avec le rendement montrent un signal faible pour la météo agrégée
(température r=+0.07, pluie r=+0.18 — ces deux variables ne capturent pas, seules, le choc de
2020) et un signal **croissant au fil de la saison pour le NDVI** : quasi nul en avril-juillet
(|r|<0.09), mais r=+0.34 en septembre et r=+0.25 en octobre. Cohérent agronomiquement : le NDVI
de fin de saison, proche de la maturité du maïs, est plus informatif sur le rendement final que
le NDVI de la phase de levée/croissance.

**Conséquence sur l'architecture** : le comté explique une part substantielle et **mesurée** de
la variance (45,1%), ce qui confirme empiriquement le choix de le retenir comme variable de
conditionnement FiLM. Le signal NDVI inégalement réparti sur les mois justifie de conserver le
vecteur mensuel complet (7 valeurs) plutôt qu'une moyenne saisonnière unique.

**Anomalie détectée et documentée** : environ 45-48% des lignes partagent des valeurs NDVI
strictement identiques avec un autre comté la même année. Diagnostic mené (vérifié sur Earth
Engine : les comtés concernés ont chacun des centaines de milliers de pixels de maïs distincts,
ce n'est donc pas un problème de petit échantillon) ; cause exacte non élucidée dans le temps
imparti. Documenté explicitement (`docs/DATA_CARD.md`) et surveillé par un test de qualité dédié
plutôt que caché.

### 4.3 Discussion des critères et recommandation

| Critère | Discussion |
|---|---|
| Nature des modalités | 2 continues de faible dimension (météo : 2) + 1 vecteur mensuel (NDVI : 7) + 1 catégorielle (comté : ~99 valeurs). Pas d'image/séquence brute dans le pipeline actuel (le NDVI est déjà agrégé par Earth Engine en moyenne par comté/mois). |
| Alignement | Résolu par la Partie A (jointure stricte rendement/NDVI sur `fips`+`year`, comptage des pertes) ; météo volontairement jointe sur `year` seul (simplification assumée, voir `docs/DATA_CARD.md`). |
| Interactions inter-modales | Voir §4.2 — hypothèse de modulation par comté, à confirmer par une étude d'ablation (Tâche 4). |
| Modalités manquantes | Le NDVI réel manque parfois (couverture nuageuse) — géré par un masque explicite et un seuil de tolérance, pas par un rejet silencieux. |
| Volume de données | Modeste (quelques centaines de lignes) — encodeurs légers (MLP, embeddings) appropriés, attention croisée/transformers non justifiés. |
| Ressources de calcul | Pas de GPU garanti — encodeurs légers, compatibles CPU. |
| Interprétabilité | FiLM et GMU restent lisibles (paramètres de modulation, valeur de porte, par comté). |

**Recommandation retenue** : fusion intermédiaire avec encodeurs légers par modalité, embedding
catégoriel pour le **comté** (`fips`), modulation **FiLM** (comté module la météo et le NDVI), porte **GMU**
sur la contribution relative météo/NDVI, et *modality dropout* à l'entraînement pour la
robustesse aux NDVI manquants. **L'attention croisée reste non justifiée en l'état** (volume
trop faible, pas de séquence/image brute dans le pipeline).

### 4.4 Architecture, équations et prototype

![Architecture de fusion](../figures/architecture_fusion.png)

Notations : `e_fips` (embedding de comté, dimension 8), `h_meteo` (dimension 16), `h_ndvi`
(dimension 16), `m_meteo, m_ndvi dans {0,1}` (masques de présence).

```
c = e_fips
(gamma_m, beta_m) = FiLM_meteo(c) ;  h_meteo' = gamma_m * h_meteo·m_meteo + beta_m
(gamma_n, beta_n) = FiLM_ndvi(c)  ;  h_ndvi'  = gamma_n * h_ndvi·m_ndvi  + beta_n
u = [h_meteo' ; h_ndvi']
g = sigmoid(W_g · u + b_g)         # porte GMU
z = [c ; g * u]
y_hat = Tete_MLP(z)
L = MSE(y_hat, y) + lambda * L_aux  (L_aux optionnelle, lambda=0 par defaut)
```

Un **prototype PyTorch réel** implémentait cette architecture au moment de la Tâche 3 et exécutait
une vraie passe avant sur un vrai batch de `data/processed/train.csv`, issu du pipeline entièrement
réel (rendement USDA NASS + météo NASA POWER + NDVI Earth Engine) — forme de sortie correcte,
aucun NaN, vérifié par 4 tests unitaires (formes, masque de modalité absente, absence de NaN,
colonnes attendues). **Mise à jour Tâche 4** : ce prototype a depuis été migré et étendu dans
`src/models/` (`encoders/`, `fusion/film_gmu.py`, `heads/`, assemblés par `multimodal.py` depuis un
fichier YAML par variante) — voir `docs/rapport/rapport_tache4.pdf` pour l'architecture finale,
l'entraînement réel et les résultats.

**Baselines prévues pour la Tâche 4** (réalisé depuis, voir `rapport_tache4.pdf`) : unimodal comté
seul, unimodal météo seule, unimodal NDVI seul, fusion simple par concaténation (sans FiLM/GMU),
fusion retenue (FiLM+GMU). Ridge/Random Forest n'ont pas été retenus au profit d'une comparaison
resserrée sur les architectures neuronales (voir justification dans `rapport_tache4.pdf`, §2).

**Protocole d'évaluation** (appliqué tel quel en Tâche 4) : RMSE et R² sur le rendement, découpage
par comté (jamais aléatoire ligne à ligne, jamais par année vu le faible nombre d'années
disponibles), ablations par masquage de modalité au test, inspection de la porte `g` par comté.

<div style="page-break-after: always;"></div>

## 5. Plan d'intégration et prochaines étapes

- `src/fusion/` (squelette déjà en place) accueillera l'encodage complet des modalités et
  l'entraînement réel (actuellement : prototype de passe avant uniquement, pas d'entraînement).
- `configs/params.yaml` sera étendu d'une section `fusion:` (dimensions d'embedding, taux de
  modality dropout, `lambda` de la perte auxiliaire) — cohérent avec le principe « aucun
  paramètre codé en dur » déjà appliqué en Partie A.
- Le suivi MLflow déjà préparé (`scripts/mlflow_demo.py`, backend SQLite local) enregistrera les
  vraies métriques d'entraînement dès que celui-ci existera.
- **Limite à lever en priorité si le projet est étendu** : la météo reste identique pour tous
  les comtés d'une même année (un seul point représentatif de l'Iowa) — une vraie granularité
  par comté (ex. centroïdes TIGER + appel NASA POWER par comté) améliorerait la précision de
  cette modalité.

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
10. Documentation officielle : DVC (dvc.org), Pandera, GitHub Actions, USDA NASS QuickStats API,
    Google Earth Engine.
