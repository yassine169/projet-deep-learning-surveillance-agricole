<div class="title-page">
<h1>Rapport final — Surveillance agricole par télédétection</h1>
<h3>Projet 7 — ING5 Data Science &amp; IA, SESAME, Module Deep Learning</h3>
<p><strong>Khedimi Yassine &amp; Riahi Fedi</strong></p>
<p>Tag de dépôt : <code>v1.0</code></p>
</div>

<div style="page-break-after: always;"></div>

## Table des matières

1. Introduction
2. Données et data card
3. Architecture DataOps/MLOps complète
4. État de l'art de la fusion multimodale
5. Modèles, entraînement, résultats
6. Évaluation approfondie, robustesse, explicabilité
7. Déploiement, monitoring, réentraînement
8. IA responsable
9. Bilan critique et répartition du travail
10. Annexes

<div style="page-break-after: always;"></div>

## 1. Introduction

### 1.1 Objectif du projet

Ce projet prédit le **rendement du maïs** (en bu/acre) par comté de l'**Iowa** (États-Unis), à
partir de trois sources multimodales : le rendement historique par comté (USDA NASS
QuickStats), la météo agrégée (NASA POWER) et l'indice de végétation NDVI mensuel (Google Earth
Engine / Sentinel-2). Il s'agit d'une tâche de **régression continue**, pas de classification —
une adaptation assumée dès la Tâche 3, documentée et répétée explicitement à chaque tâche
suivante lorsque l'énoncé générique du cahier des charges supposait implicitement une
classification multimodale (image/texte/audio).

Le projet a été mené en six tâches successives, chacune documentée par son propre rapport
intermédiaire (conservés en annexe, §10.2) :

| Tâche | Contenu | Statut |
|---|---|---|
| 1-2 | Identification des sources, premières collectes en notebook | Acquis (hors périmètre de ce rapport) |
| 3 | Pipeline DataOps automatisé/testé/versionné + étude de fusion multimodale | Terminée |
| 4 | Implémentation et entraînement des modèles (baselines + fusion) | Terminée |
| 5 | Évaluation rigoureuse, optimisation (Optuna), explicabilité, sélection du modèle final | Terminée |
| 6 | Packaging, API, conteneurisation, monitoring, dérive, réentraînement, IA responsable | Terminée |

### 1.2 Principe directeur : ne jamais fabriquer un résultat

Un principe a été appliqué de bout en bout, et sera visible à de nombreuses reprises dans ce
rapport : **chaque chiffre cité a été obtenu par une exécution réelle**, jamais estimé ou
inventé, et **chaque limite ou bug rencontré est documenté explicitement** plutôt que dissimulé.
Ce choix a un coût (certains résultats sont négatifs ou nuancés, par exemple la fusion qui
n'apporte pas de gain brut en Tâche 4) mais produit une évaluation plus honnête et plus utile
qu'un rapport optimisé pour paraître positif.

### 1.3 Changement de jeu de données

Une première version du projet (Tâches 1-2) utilisait un jeu de données Kaggle multi-pays
(2008-2013, 9 cultures) avec un NDVI **simulé** par bruit aléatoire — Sentinel-2 ne couvrant pas
cette période. Il a été remplacé, dès la Tâche 3, par un jeu de données **entièrement réel, de
bout en bout** : rendement du maïs par comté de l'Iowa (2019-2021), météo NASA POWER, NDVI réel
mensuel Sentinel-2 via Google Earth Engine. Cette décision a été prise pour obtenir un pipeline
dont chaque composant est vérifiable par exécution réelle, au prix d'un volume de données plus
modeste (267 lignes contre 1 427 précédemment) et d'une seule culture au lieu de neuf — des
contraintes assumées et documentées dans tout le reste du rapport.

### 1.4 Résultats clés, en un coup d'œil

- **Modèle final retenu** : `fusion_retenue_optimized` (FiLM + GMU conditionné par le comté,
  hyperparamètres optimisés par Optuna), RMSE test = **14,934 ± 0,673** bu/acre (5 graines),
  quasi à parité avec le meilleur modèle unimodal (météo seule, 14,362 ± 0,100).
- **Pourquoi la fusion malgré une parité brute ?** Parce qu'elle est nettement plus robuste aux
  modalités manquantes (§6.4) et généralise mieux sous décalage temporel (§6.4), deux propriétés
  qui comptent davantage qu'un gain de RMSE marginal pour un service déployé en production.
- **Service de bout en bout fonctionnel et vérifié** : API FastAPI conteneurisée, chargeant le
  modèle exclusivement depuis le registre MLflow (alias `production`), supervisée par
  Prometheus/Grafana, avec détection de dérive et boucle de réentraînement champion/challenger
  démontrée en conditions réelles (§7).
- **Cinq bugs réels trouvés et corrigés** pendant le projet (détaillés dans leurs sections
  respectives), chacun diagnostiqué par exécution réelle plutôt que supposé : agrégation NASS,
  échelle Earth Engine, instabilité du token "comté inconnu", explosion numérique de
  normalisation sous décalage temporel, portabilité des chemins MLflow en conteneur.

<div style="page-break-after: always;"></div>

## 2. Données et data card

### 2.1 Sources

| Modalité | Source | Méthode | Statut |
|---|---|---|---|
| Rendement du maïs par comté | USDA NASS QuickStats (API publique) | Clé personnelle gratuite, `agg_level_desc=COUNTY`, `state_alpha=IA` | Collecté réellement, 273 lignes brutes (2019-2021) |
| Météo | NASA POWER (API `temporal/daily/point`) | Gratuite, sans authentification, **un seul point représentatif de l'Iowa** | Collecté réellement |
| NDVI (végétation) | Sentinel-2 L2A via Google Earth Engine, masqué culture (`USDA/NASS/CDL`) + nuages (bande `SCL`) | Compte de service Earth Engine, `reduceRegions` par comté/mois | Collecté réellement, 297 lignes, 99 comtés x 3 ans |

Volume final après fusion/nettoyage : **267 lignes, 99 comtés, 3 années (2019-2021)**, découpage
train/val/test **par comté** (184/42/41 lignes, 69/15/15 comtés) — jamais par ligne ni par
année, pour éviter toute fuite d'identité de comté entre les ensembles.

### 2.2 Deux problèmes de données réels, trouvés et corrigés

1. **Pseudo-comté agrégé NASS** : l'API renvoie une ligne `"OTHER (COMBINED) COUNTIES"`
   (fips `19998`) regroupant des comtés trop petits pour être publiés individuellement — pas une
   vraie entité géographique, sans NDVI possible. Détecté et filtré explicitement (6 lignes sur
   273 retirées, log dédié) plutôt que de le laisser échouer silencieusement à la jointure.
2. **Valeurs NDVI dupliquées entre comtés** (anomalie partiellement non résolue) : 45 à 48%
   des lignes du jeu fusionné partagent des valeurs NDVI strictement identiques (15 décimales)
   avec un ou plusieurs autres comtés la même année. Diagnostic mené : ce n'est pas un problème
   de petit échantillon de pixels (770 000 à 930 000 pixels de maïs par comté concerné,
   vérifié) ; un premier correctif (`scale=10` explicite dans `reduceRegions`) a été appliqué
   mais n'a pas résolu le problème. La cause exacte reste non élucidée dans le temps imparti.
   Un test de qualité dédié (`tests/test_quality.py`) surveille toute aggravation de cette
   anomalie à chaque exécution du pipeline — documentée, pas cachée.

### 2.3 Biais et limites connus

- **Une seule culture (maïs)** : contrairement à l'ancien jeu de données (9 cultures), il n'y a
  plus de variable catégorielle "culture" expliquant l'essentiel de la variance. Analyse refaite
  sur les vraies données : le **comté** explique 45,1% de la variance du rendement (ANOVA, eta²),
  et l'**année** 30,1% — confirmant empiriquement le choix de conditionner l'architecture de
  fusion sur le comté plutôt que sur une variable de culture devenue constante.
- **Choc climatique de 2020 non capturé par la météo actuelle** : le rendement moyen chute
  nettement en 2020 (175,0 bu/acre contre 194,3 et 200,3 les deux autres années), cohérent avec
  le *derecho* (tempête de vent) qui a frappé l'Iowa en août 2020. Les deux variables météo
  actuelles (température et pluie moyennes annuelles) ont des corrélations marginales quasi
  nulles avec le rendement (r=+0,07 et r=+0,18) — elles ne capturent pas ce choc, une limite de
  granularité documentée et retrouvée dans plusieurs analyses ultérieures (§6.4, §6.5).
- **Météo non différenciée par comté** : un seul point météo pour tout l'État de l'Iowa, réutilisé
  pour tous les comtés d'une même année — simplification volontaire, documentée comme la
  principale fragilité du système (confirmé par les tests de robustesse, §6.4).
- **NDVI manquant par mois/comté** : 13 à 22% de valeurs manquantes selon le mois (couverture
  nuageuse), sous le seuil de tolérance configuré.
- **Seulement 3 années** : volume temporel limité, qui motive un découpage par comté plutôt que
  par année, et qui limite la portée du test de décalage temporel (§6.4) à une démonstration de
  méthode plutôt qu'un résultat définitif.

### 2.4 Données personnelles (loi tunisienne n°2004-63 et RGPD)

Aucune des trois modalités utilisées ne constitue une donnée personnelle, ni au sens de la loi
tunisienne n°2004-63 ni au sens du RGPD (art. 4(1)) : aucune ne se rapporte, directement ou
indirectement, à une personne physique identifiée ou identifiable. Les comtés sont des unités
administratives géographiques, le rendement est un indicateur agrégé publié par l'USDA — pas une
donnée attribuable à un exploitant nommé.

| Critère | Loi tunisienne n°2004-63 | RGPD | Application au projet |
|---|---|---|---|
| Définition | Information se rapportant à une personne physique identifiée/identifiable (art. 4) | Identique dans l'esprit (art. 4(1)) | Aucune donnée ne remplit ce critère |
| Base légale | Consentement ou autorisation INPDP | Un des 6 fondements de l'art. 6 | Non applicable |
| Conservation | Limitée à la finalité (art. 4) | Limitation de la conservation (art. 5(1)(e)) | Sans objet (statistiques publiques) |
| Minimisation | Collecte limitée à la finalité (art. 4) | Minimisation (art. 5(1)(c)) | Respectée par construction (3 modalités strictement nécessaires) |

**Conséquence** : ni l'INPDP ni une analyse d'impact RGPD ne s'appliquent à ce projet dans sa
forme actuelle — un constat honnête plutôt qu'une conformité fabriquée pour un cas qui ne s'y
prête pas. Ce constat devrait être reconfirmé si le projet évoluait vers une collecte de données
nominatives (identité d'exploitant, coordonnées bancaires), hors périmètre actuel.

Data card complète (prétraitements détaillés, procédure de reproduction de la collecte réelle) :
`docs/DATA_CARD.md` (annexe, §10.2).

<div style="page-break-after: always;"></div>

## 3. Architecture DataOps/MLOps complète

![Architecture MLOps complète](../figures/architecture_mlops_complete.png)

### 3.1 Pipeline DataOps (Tâche 3)

Huit étapes orchestrées par DVC, chacune un module Python indépendant, entièrement paramétré par
`configs/params.yaml` (aucun chemin ni seuil codé en dur) :

```
ingest_yield / ingest_weather / ingest_ndvi  ->  validate_raw (Pandera)
  ->  clean_yield  ->  align  ->  split (par comté, normalisation train-only)
  ->  test (suite pytest complète)
```

Une seule commande (`make pipeline` = `dvc repro`) reconstruit tout depuis les sources, et ne
rejoue que les étapes dont une dépendance (code, données, paramètre) a changé — vérifié
concrètement (idempotence réelle : relancer immédiatement affiche *"up to date"*).

**Outils retenus et justification (résumé, détail complet dans `docs/justification_outils.md`)**
: DVC + remote local (gratuit, pas de compte cloud), Pandera + pytest pour la validation,
GitHub Actions pour l'intégration continue (mode simulé, aucun identifiant exposé), MLflow
(local, SQLite) pour le suivi d'expériences, `xhtml2pdf` pour la génération de ce rapport (pur
Python, pas de dépendance système).

**Bonus DataOps livrés** : conteneurisation Docker du pipeline, rapport de qualité HTML
automatique, détection de dérive entre deux versions des données (`scripts/detect_drift.py`,
réutilisé tel quel en Tâche 6, §7.4), tableau de bord Streamlit de suivi.

### 3.2 Extension MLOps (Tâches 4 à 6)

Le pipeline DataOps a été étendu en pipeline MLOps complet, sans jamais dupliquer le
prétraitement entre entraînement et inférence :

1. **Entraînement** (`src/train.py`) : 5 variantes de modèle assemblées depuis
   `configs/models/*.yaml` (changer d'architecture = changer un fichier YAML, jamais le code),
   5 graines par variante, suivi MLflow systématique (paramètres, métriques par époque, hash du
   commit Git et du `dvc.lock`).
2. **Optimisation** (`src/optimization/optimize.py`, Tâche 5) : recherche d'hyperparamètres
   Optuna, budget identique entre variantes.
3. **Registre de modèles** (`src/model_selection.py`, Tâche 5) : le modèle final est enregistré
   dans le registre MLflow avec l'alias `production`, et les artefacts nécessaires à l'inférence
   (config, vocabulaire de comtés, statistiques de normalisation) tracés dans la **même run**
   que le modèle — traçabilité complète d'une version de modèle à un commit Git et une version
   de données.
4. **API de service** (`src/serving/`, Tâche 6) : charge le modèle **exclusivement** depuis cet
   alias, jamais un fichier copié à la main ; le prétraitement d'inférence réutilise les mêmes
   modules Python que l'entraînement (pas de logique dupliquée), vérifié par un test de
   cohérence dédié.
5. **Conteneurisation** (`Dockerfile.api`, `docker-compose.yml`, Tâche 6) : API, interface
   MLflow, démo, Prometheus, Grafana, orchestrés ensemble.
6. **Monitoring et réentraînement** (`src/monitoring/`, Tâche 6) : surveillance technique
   (Prometheus/Grafana), détection de dérive (tests statistiques), boucle de réentraînement
   champion/challenger qui referme la boucle vers le registre MLflow.

Cette extension est détaillée section 7 ; l'entraînement et les résultats sont détaillés
sections 5 et 6.

<div style="page-break-after: always;"></div>

## 4. État de l'art de la fusion multimodale

### 4.1 Les trois niveaux classiques de fusion

- **Fusion précoce** : les représentations de chaque modalité sont concaténées **avant**
  l'apprentissage du modèle principal. Simple, mais suppose un alignement déjà réalisé.
- **Fusion tardive** : un modèle indépendant par modalité, décisions combinées ensuite (vote,
  moyenne, stacking). Modulaire et robuste si une modalité manque, mais perd les interactions
  fines entre modalités.
- **Fusion intermédiaire** : chaque modalité passe par son propre encodeur ; ce sont les
  représentations latentes qui sont combinées, au sein du réseau, avant la tête de prédiction.
  Capte le mieux les interactions non linéaires entre modalités.

### 4.2 Mécanismes de fusion retenus pour comparaison

| Mécanisme | Principe |
|---|---|
| Concaténation | Empile les représentations ; traitement statique, le même poids pour tout exemple |
| GMU (*Gated Multimodal Unit*) [4] | Porte sigmoïde apprise qui pondère la contribution de chaque modalité, exemple par exemple |
| FiLM (*Feature-wise Linear Modulation*) [5] | Une variable de conditionnement apprend `(gamma, beta)` qui module (échelle + décalage) une autre représentation — interaction conditionnelle, pas juste une pondération statique |
| TFN / LMF [2][3] | Produit tensoriel (complet ou factorisé) des représentations — explosion combinatoire pour TFN, atténuée par LMF |
| Attention croisée / transformers [6][7] | Expressif, mais demande un volume de données important, non disponible ici |
| Alignement contrastif (CLIP) [8] | Pensé pour la recherche/l'alignement cross-modal, pas pour une régression supervisée directe |

### 4.3 Tableau comparatif complet (avantages, limites, conditions d'usage)

| Approche | Avantages | Limites | Conditions d'usage |
|---|---|---|---|
| Fusion précoce | Simple, peu de paramètres supplémentaires | Suppose un alignement déjà comparable ; pas d'interaction riche | Modalités déjà homogènes, peu de redondance/conflit |
| Fusion tardive | Modularité (architecture adaptée par modalité) ; robuste si une modalité manque | Perd les interactions fines ; les erreurs ne se corrigent pas mutuellement avant décision | Modalités très différentes en maturité/disponibilité |
| Intermédiaire — concaténation | Simple, bon compromis par défaut | Pas d'interaction *conditionnelle* explicite | Peu de modalités, volume modeste, bonne baseline |
| Intermédiaire — GMU/FiLM | Pondère/conditionne dynamiquement selon l'exemple ; reste interprétable | Un peu plus de conception que la concaténation simple | Modalité parfois bruitée, ou variable catégorielle qui module fortement une variable continue |
| Intermédiaire — TFN/LMF | Capture explicitement les interactions d'ordre 2/3 | TFN : explosion de paramètres ; LMF atténue ce coût mais reste plus complexe | Peu de modalités, volume suffisant pour estimer ces interactions |
| Attention croisée / transformers | Très expressif, état de l'art vision+texte/séquence | Demande beaucoup de données/calcul ; sur-apprentissage sur petit volume | Modalités riches en séquence/image, milliers à millions d'exemples |
| Alignement contrastif (CLIP) | Excellent pour la recherche/l'alignement cross-modal | Pas conçu pour une régression supervisée directe | Recherche d'image par texte, pré-entraînement à grande échelle |

**Discussion des critères sur nos données** : nature des modalités (deux continues de faible
dimension + une catégorielle, pas d'image/séquence), alignement déjà résolu par jointure stricte
(`fips`, `year`), interactions inter-modales fortes et conditionnelles (démontrées ci-dessous),
volume très modeste (184 lignes d'entraînement — exclut toute architecture gourmande en
données), pas de GPU garanti, et besoin d'interprétabilité important pour un projet agronomique
(FiLM/GMU restent lisibles : paramètres `(gamma, beta)` par comté, valeur de la porte GMU).

### 4.4 Choix argumenté, basé sur les données réellement mesurées

Décomposition de variance du rendement (ANOVA, eta²) sur le jeu de données réel (267 lignes) :
le **comté** explique **45,1%** de la variance, l'**année** 30,1%. Les corrélations marginales
météo/NDVI avec le rendement restent faibles (|r| < 0,2 pour la météo), mais le NDVI de fin de
saison (septembre : r=+0,34, octobre : r=+0,25) est nettement plus informatif que le NDVI précoce
(avril-juillet, |r| < 0,09) — cohérent avec la physiologie du maïs (le NDVI proche de la
maturité reflète mieux le potentiel de rendement final).

**Conclusion pour l'architecture** : il existe une interaction conditionnelle mesurée entre le
comté (catégoriel) et les variables continues (météo, NDVI) — le comté doit pouvoir **moduler**
la façon dont ces variables sont utilisées, pas seulement être concaténé à côté. C'est
exactement ce que modélise FiLM. Le volume de données (184 lignes d'entraînement, 69 comtés)
exclut en revanche tout mécanisme d'attention croisée ou transformer (besoin de milliers à
millions d'exemples [6][7]) : des encodeurs légers (MLP, embeddings de faible dimension) sont
plus appropriés.

### 4.5 Architecture retenue : FiLM + GMU conditionné par le comté

```
e_fips = Embedding(comte, d=8)                         # conditionnement c = e_fips
(gamma_m, beta_m) = MLP_FiLM_meteo(c)  ;  h_meteo' = gamma_m * h_meteo + beta_m
(gamma_n, beta_n) = MLP_FiLM_ndvi(c)   ;  h_ndvi'  = gamma_n * h_ndvi  + beta_n
u = concat(h_meteo', h_ndvi')  ;  g = sigmoid(W_g . u + b_g)  ;  z_continu = g * u
z = concat(c, z_continu)  ;  y_hat = MLP_tete(z)
```

Masquage des modalités manquantes natif (mis à zéro avant la porte GMU, qui apprend alors à
reporter le poids sur l'autre modalité continue) ; *modality dropout* à l'entraînement pour
habituer le réseau à fonctionner sans une modalité présente.

**Baselines de comparaison retenues** : unimodal comté seul, unimodal météo seule, unimodal NDVI
seul, fusion simple (concaténation, sans FiLM/GMU), fusion tardive — cinq variantes entraînées
avec exactement le même protocole, permettant d'isoler la contribution de chaque modalité et de
chaque mécanisme (voir ablations, §6.3).

Référence bibliographique complète en §10.5 ; détail intégral de l'étude (tableaux comparatifs
des 9 mécanismes de fusion, discussion des 7 critères du cahier des charges) :
`docs/partie_B_fusion.md` (annexe).

<div style="page-break-after: always;"></div>

## 5. Modèles, entraînement, résultats

### 5.1 Chargement des données et architecture modulaire

`MultimodalDataset` (`src/data/dataset.py`) lit directement les CSV produits par le pipeline
DataOps — aucun nouveau découpage ni prétraitement dupliqué. La normalisation réutilise
`normalization_stats.json` calculé **sur le train seul** en Tâche 3. L'architecture du modèle
est assemblée depuis une configuration YAML par `src/models/multimodal.py` :

```
src/models/encoders/   county.py (embedding), weather.py (MLP), ndvi.py (MLP)
src/models/fusion/     concat.py, late.py, film_gmu.py
src/models/heads/      regression.py
```

### 5.2 Un vrai bug trouvé et corrigé : le token "comté inconnu"

Le découpage par comté (choisi pour éviter toute fuite) rend les comtés de train, validation et
test **entièrement disjoints**. Un indice "comté inconnu" (token hors-vocabulaire) est donc
utilisé pour **100% des exemples de validation/test**. Problème découvert en pratique : cet
indice n'étant jamais sélectionné pendant l'entraînement, son embedding restait à son
initialisation aléatoire — FiLM l'utilisait tel quel comme variable de modulation, injectant du
bruit dans les représentations météo/NDVI. Première exécution : RMSE de test **65,7 ± 20,5**
(instable). **Correctif** : un *"county UNK dropout"* remplace aléatoirement, uniquement à
l'entraînement, l'indice réel d'un comté par l'indice "inconnu" — une technique standard pour
entraîner un token hors-vocabulaire. Après correctif : RMSE de test **16,5 ± 0,1** (stable). Ce
bug, et son mécanisme de correction, se sont révélés être **le composant le plus critique de
toute l'architecture** — confirmé expérimentalement par l'ablation de la Tâche 5 (§6.3).

### 5.3 Résultats comparatifs (protocole Tâche 4, 3 graines, hyperparamètres par défaut)

| Modèle | Modalités | RMSE test | R² test | Paramètres |
|---|---|---|---|---|
| Unimodal météo | météo | **14,37 ± 0,09** | 0,505 | 609 |
| Unimodal NDVI | ndvi | 25,08 ± 0,63 | -0,51 | 417 |
| Unimodal comté | comté | 20,49 ± 0,01 | -0,01 | 721 |
| Fusion simple | comté+météo+ndvi | 15,94 ± 1,40 | 0,39 | 1 681 |
| Fusion retenue | comté+météo+ndvi | 16,48 ± 0,11 | 0,35 | 3 313 |

**La fusion n'apporte pas de gain mesuré sur le RMSE brut** (résultat négatif établi
rigoureusement, pas dissimulé) : météo seule reste le meilleur modèle du tableau. En revanche,
masquer une modalité au test révèle le vrai bénéfice de l'architecture retenue :

| Modalité masquée | Dégradation RMSE — fusion simple | Dégradation RMSE — fusion retenue |
|---|---|---|
| Comté | +2,59 | +0,00 |
| Météo | **+129,41** | **+5,02** |
| NDVI | +24,84 | +0,60 |

`fusion_simple` dépend presque entièrement de la météo (quasi inutilisable sans elle) ;
`fusion_retenue` est beaucoup plus robuste à n'importe quelle modalité manquante — conséquence
directe du *modality dropout* et de la porte GMU. **Ce résultat négatif en RMSE brut, nuancé par
l'optimisation d'hyperparamètres (Tâche 5, §6.2), motive la poursuite du projet avec la fusion
plutôt qu'avec la météo seule.**

### 5.4 Analyse complémentaire et bonnes pratiques d'entraînement

- **Déséquilibre entre modalités** : masquer la météo dégrade le RMSE de +129 chez
  `fusion_simple` (domination quasi totale) contre seulement +5 chez `fusion_retenue` — la porte
  GMU réduit concrètement cette domination plutôt que de la cacher.
- **Sur/sous-apprentissage** : une analyse automatique (`src/analyze_results.py`) compare la
  tendance de la perte d'entraînement et du RMSE de validation sur les derniers épisodes de
  chaque meilleure graine. Seul `unimodal_county` montre un signal de sur-apprentissage, atténué
  en pratique par la sauvegarde du meilleur point de contrôle (pas le dernier).
- **Bonnes pratiques appliquées systématiquement** : graines fixées (Python, NumPy, PyTorch),
  sélection du modèle sur la validation uniquement, arrêt anticipé (patience), le test n'étant
  évalué qu'une seule fois par graine finale — jamais pendant une recherche d'hyperparamètres
  (celle-ci n'intervient qu'en Tâche 5).

### 5.5 Intégration continue et bugs détectés par la CI elle-même

L'ajout d'un entraînement de fumée en CI (1 époque, 1 graine, échantillon réduit) a révélé un
vrai bug : avec un seul échantillon, la variance de la météo est nulle, et la normalisation
`(x - moyenne) / écart-type` divise par zéro. Corrigé par un epsilon (`1e-8`) au dénominateur,
sans effet sur les résultats en mode réel (revérifié par comparaison des RMSE avant/après). Ce
même principe — reproduire exactement l'environnement de CI en local pour diagnostiquer un échec
plutôt que de deviner depuis les logs — a été réutilisé avec succès en Tâche 6 pour valider la
stack conteneurisée complète (§7.3).

**Bonus Tâche 4 livrés au-delà du minimum demandé** : trois baselines unimodales au lieu du
minimum habituel de deux (pour isoler la contribution de chaque modalité individuellement) ;
deux implémentations de fusion (concaténation **et** fusion tardive) alors qu'une seule était
requise ; détection automatique de sur-apprentissage plutôt qu'une lecture visuelle manuelle des
courbes ; traçabilité renforcée (hash du commit Git **et** de `dvc.lock` à chaque run MLflow).

Détail complet (fusion tardive en bonus, détection automatique de sur-apprentissage, diagnostic
du conflit `pyarrow`/PyTorch) : `docs/rapport/rapport_tache4.pdf` (annexe, §10.2).

<div style="page-break-after: always;"></div>

## 6. Évaluation approfondie, robustesse, explicabilité

### 6.1 Protocole d'évaluation rigoureux : incertitude et significativité

**Intervalles de confiance bootstrap** (10 000 ré-échantillonnages, sur la meilleure graine de
chaque variante, test n=41) :

| Modèle | RMSE (point) | IC 95% RMSE | R² (point) |
|---|---|---|---|
| unimodal_weather | 14,23 | [11,76 ; 16,41] | 0,515 |
| unimodal_ndvi | 24,21 | [19,31 ; 28,90] | -0,405 |
| unimodal_county | 20,48 | [16,90 ; 23,67] | -0,006 |
| fusion_simple | 15,98 | [13,46 ; 18,42] | 0,388 |
| **fusion_retenue** | 16,68 | [14,10 ; 19,05] | 0,334 |

**Tests de Wilcoxon appariés** (par graine, n=5) : fusion_retenue vs unimodal_weather, différence
+1,996, p=0,0625 ; fusion_retenue vs fusion_simple, différence +0,316, p=0,8125 — non
significatifs à 5% dans les deux cas. **Limite assumée** : avec n=5 graines appariées, le p le
plus petit possible pour un test de Wilcoxon bilatéral est déjà 0,0625, strictement supérieur au
seuil de 5% **quel que soit l'écart réel** — le test ne peut donc jamais être "significatif" ici
par construction. Il est rapporté par souci de conformité méthodologique, mais l'évidence réelle
repose sur la cohérence entre l'IC bootstrap, l'ablation (§6.3) et les tests de robustesse
(§6.4), pas sur ce seul test.

**Analyse d'erreurs** : les pires prédictions du test partagent un point commun frappant — les
comtés GREENE et CARROLL apparaissent chacun deux fois (années différentes), avec des erreurs
dans les deux sens (sur- et sous-estimation), signe d'un comportement systématique par comté
plutôt que d'un bruit aléatoire par ligne, cohérent avec la généralisation structurellement
difficile à un comté jamais vu (§5.2) combinée à une météo à un seul point pour tout l'État.

### 6.2 Optimisation des hyperparamètres (Optuna)

Recherche Optuna (TPE + `MedianPruner`), budget identique pour les 5 variantes (15 essais, 80
epochs max, patience 12). Après ré-entraînement complet (5 graines, protocole final) de la
meilleure configuration pour `fusion_retenue` :

| Variante | RMSE test (défaut) | RMSE test (optimisé Optuna) |
|---|---|---|
| fusion_retenue | 16,358 ± 0,360 | **14,934 ± 0,673** |
| unimodal_weather (référence) | 14,362 ± 0,100 | — |

**L'optimisation seule ferme la quasi-totalité de l'écart** entre la fusion et la météo seule
(+2,00 RMSE à l'origine, +0,57 résiduel). L'importance des hyperparamètres (fANOVA) montre que
les taux de dropout (`modality_dropout`, `county_unk_dropout`) et le taux d'apprentissage des
encodeurs sont les plus déterminants — cohérent avec l'ablation ci-dessous.

### 6.3 Études d'ablation (5 graines, RMSE test)

| Configuration | RMSE | Écart vs modèle complet |
|---|---|---|
| **Modèle complet** | 16,36 ± 0,36 | — |
| Sans comté (-> météo seule) | 14,36 ± 0,10 | -2,00 |
| Sans météo (-> NDVI seule) | 25,34 ± 0,59 | +8,98 |
| Sans NDVI (-> comté seul) | 20,49 ± 0,00 | +4,13 |
| Concaténation (sans FiLM/GMU) | 16,04 ± 1,10 | -0,32 |
| Fusion tardive | 17,76 ± 1,01 | +1,40 |
| Sans *modality dropout* | 16,72 ± 0,91 | +0,36 |
| **Sans *county UNK dropout*** | **54,91 ± 21,04** | **+38,55** |

Retirer le *county UNK dropout* reproduit expérimentalement l'instabilité catastrophique déjà
diagnostiquée (§5.2) : de loin le composant le plus critique de l'architecture, bien plus que
FiLM/GMU eux-mêmes.

### 6.4 Robustesse

**Modalités manquantes** (fusion_retenue, RMSE de base 16,68) :

| Taux manquant | Comté | Météo | NDVI |
|---|---|---|---|
| 0% | 16,68 | 16,68 | 16,68 |
| 25% | 16,68 | 18,21 | 16,77 |
| 50% | 16,68 | 19,69 | 16,49 |
| 100% | 16,68 | 22,01 | 16,42 |

Le comté est totalement insensible au masquage par construction architecturale (il est la
variable de *conditionnement* FiLM, jamais multipliée par le masque) ; la météo dégrade
progressivement (+5,3 à 100% manquant) ; le NDVI n'aggrave presque pas, et améliore même
légèrement le RMSE à 100% — cohérent avec son anomalie de données (§2.2) : ce signal semble
apporter plus de bruit que d'information utile.

**Bruit, valeurs aberrantes et incohérence entre modalités** : très sensible à un bruit modéré
sur la météo (RMSE presque doublé à 1 sigma de bruit gaussien, et seulement 10% de valeurs
aberrantes suffisent à faire passer le RMSE de 16,7 à 25,1) — la qualité de la météo d'entrée est
le facteur dominant de fiabilité en production. Mélanger la météo entre exemples de test change
nettement les prédictions (corrélation de 0,17 seulement avec les prédictions normales, contre
0,84 pour un mélange du NDVI) : le modèle suit activement la météo même rendue incohérente,
alors qu'il s'appuie peu sur le NDVI — cohérent avec les deux résultats précédents.

**Décalage temporel** (entraînement 2019 -> test 2021, bug réel trouvé et corrigé : une
normalisation qui divisait par un écart-type quasi nul au sein d'une seule année explosait
numériquement, corrigée par un plancher d'écart-type inter-années) :

| Modèle | RMSE split par entité (principal) | RMSE sous décalage temporel |
|---|---|---|
| unimodal_weather | 14,36 ± 0,10 | 26,30 ± 1,68 |
| **fusion_retenue** | 16,36 ± 0,36 | **20,79 ± 2,73** |

**Le classement s'inverse sous décalage temporel** : la fusion dégrade nettement moins que la
météo seule — la météo, réduite à une quasi-constante par année, est extrêmement fragile d'une
année sur l'autre, alors que la fusion peut s'appuyer sur le comté (recouvrement train/test de
92,9% ici) et le NDVI. **Argument décisif pour le choix du modèle final** (§6.6).

### 6.5 Explicabilité

**Valeurs de Shapley exactes** (8 sous-ensembles, fonction caractéristique = -RMSE test) :
météo = 5,2105, NDVI = -0,3734 (contribution négative, cohérente avec son anomalie de données),
**comté = 0,0000 exactement** — non pas une coïncidence mais une conséquence architecturale
directe : le comté est la variable de conditionnement FiLM, jamais masquée dans la fonction
caractéristique. **À ne pas lire comme "le comté ne sert à rien"** : la porte GMU calculée par
comté (sur le train, car 100% des comtés de test sont "inconnus" par construction) varie
réellement (moyenne 0,830, de 0,510 à 0,990 selon le comté), montrant un effet mesurable du
conditionnement sur le comportement interne du modèle, invisible au seul Shapley par masquage.

**Importance par permutation intra-modalité** : la température moyenne (`avg_temp_nasa`) est de
loin la variable individuelle la plus importante (+6,668 RMSE si mélangée), plus de 3x l'effet
des précipitations (+2,038). Côté NDVI, seul le mois d'août a un effet dégradant notable
(+0,504, cohérent avec la fenêtre de remplissage du grain en Iowa) ; juillet dégrade
*négativement* le mélanger améliore le RMSE (-0,963) — renforçant l'hypothèse que certaines
colonnes NDVI apportent plus de bruit que de signal utile.

**Interactions entre modalités** (résidu de type EMAP, Hessel & Lee 2020, bonus) : sur un
échantillon de 10 exemples de test, le résidu d'interaction (prédiction complète moins baseline
moins somme des contributions marginales de chaque modalité seule) est non nul pour tous les
exemples (moyenne 0,984, min 0,146, max 3,358) — le modèle exploite une vraie interaction entre
modalités plutôt qu'une simple addition de contributions indépendantes, cohérent avec le choix
architectural FiLM (la météo/NDVI sont modulées conditionnellement au comté).

**Validation des explications** : un test de fidélité (retirer les modalités dans l'ordre
Shapley donne une aire sous la courbe de RMSE de 43,27, contre 39,92 en moyenne sur les 6 ordres
aléatoires possibles — l'ordre par importance dégrade donc plus vite, signe d'une explication
fidèle) ; un sanity check par randomisation des poids (Adebayo et al. 2018, bonus) donne des
Shapley quasi nuls sur un modèle non entraîné (`{comté: 0,0 ; météo: 0,0074 ; ndvi: 0,0}`, écart
maximal 5,20 avec le modèle entraîné) — **verdict PASS** : l'explication reflète un comportement
appris, pas un artefact de l'architecture ou du calcul.

**Galerie d'exemples** (bonus) : sur les 5 meilleures et 5 pires prédictions du test, les bonnes
prédictions ont des contributions météo/NDVI de même signe qui se renforcent, alors que les
mauvaises prédictions ont souvent une contribution météo qui pousse dans le mauvais sens d'une
ampleur importante — cohérent avec l'analyse d'erreurs du §6.1 (comtés rares/extrêmes mal
couverts par une météo à un seul point pour tout l'État).

### 6.6 Sélection du modèle final

| Candidat | RMSE test (5 graines) | Latence p50/p95 |
|---|---|---|
| unimodal_weather | 14,362 ± 0,100 | 0,286 / 0,479 ms |
| fusion_retenue (défaut) | 16,358 ± 0,360 | 0,711 / 2,172 ms |
| **fusion_retenue_optimized** | **14,934 ± 0,673** | 0,688 / 1,062 ms |

**Modèle final retenu : `fusion_retenue_optimized`**, pour trois raisons convergentes :
performance quasi à parité après optimisation (1), robustesse aux modalités manquantes/bruitées
(2), et meilleure généralisation sous décalage temporel (3) — l'inverse du split principal.
Enregistré dans le registre MLflow avec l'alias `production`.

**Limite assumée** : les tests de robustesse et d'explicabilité ont été conduits sur la
configuration par défaut de `fusion_retenue`, avant l'optimisation Optuna (architecture
identique, seuls les hyperparamètres changent ; l'ablation de masquage du comté confirme une
dégradation nulle aussi sur la configuration optimisée, mais les autres résultats qualitatifs
n'ont pas été re-vérifiés numériquement sur `fusion_retenue_optimized`).

Détail complet (IC bootstrap, tests de Wilcoxon, résidu d'interaction EMAP, galerie d'exemples) :
`docs/rapport/rapport_tache5.pdf` (annexe, §10.2).

<div style="page-break-after: always;"></div>

## 7. Déploiement, monitoring, réentraînement

### 7.1 Packaging et registre de modèles

Le modèle final est chargé **exclusivement** depuis le registre de modèles MLflow (alias
`production`), jamais un fichier copié à la main. Les artefacts nécessaires à l'inférence
(`model_config.yaml`, `county_vocab.json`, `normalization_stats.json`) sont tracés dans la
**même run** que le modèle, avec le hash du commit Git et du `dvc.lock` associés. Deux tests
garantissent l'intégrité du service : un test de non-régression (le modèle chargé depuis le
registre produit exactement la même sortie que le checkpoint d'origine) et un test de cohérence
entraînement/inférence (le même exemple produit la même représentation tensorielle via le
prétraitement d'inférence et via le Dataset d'entraînement).

### 7.2 API d'inférence (FastAPI)

| Point d'accès | Rôle |
|---|---|
| `POST /predict` | Prédiction + modalités utilisées/manquantes + IC bootstrap 95% (`rmse_95ci_bu_acre`, remplace un score de confiance arbitraire par une incertitude déjà mesurée en Tâche 5) |
| `POST /explain` (bonus) | Contribution Shapley par exemple, réutilise directement `src/explainability.py` de la Tâche 5 |
| `GET /health` | État du service et du modèle chargé |
| `GET /model-info` | Version, date d'entraînement, métriques de référence, lien vers la model card |
| `GET /metrics` | Métriques Prometheus |

Validation Pydantic stricte ; gestion des modalités manquantes identique à celle étudiée en
Tâche 5 (masque à zéro, signalée explicitement dans la réponse plutôt que silencieusement — y
compris le cas particulier où masquer le comté est un no-op pour la prédiction, propriété
architecturale documentée et signalée dans la réponse). **Un bug réel trouvé par test manuel** :
le comté apparaissait simultanément dans `modalities_used` et `missing_modalities` quand `fips`
était absent — corrigé, avec une assertion de non-régression ajoutée au test correspondant.

**Performance mesurée** (`scripts/benchmark_api.py`) : latence p50=29,8 ms / p95=44,7 ms en
séquentiel, ~60 req/s en concurrent à 8 workers. Démo interactive Streamlit
(`app/demo_predict.py`), testée en conditions réelles (serveur démarré, requêtes HTTP 200).

### 7.3 Conteneurisation et CI/CD

Dockerfile multi-étapes, utilisateur non-root ; `docker-compose.yml` orchestre 5 services :

| Service | Rôle |
|---|---|
| `api` | API FastAPI, charge le modèle depuis le registre MLflow monté en volume |
| `mlflow-ui` | Interface web MLflow (paquet complet, isolé de PyTorch) |
| `demo` | Démo Streamlit (`app/demo_predict.py`) |
| `prometheus` | Scrape `/metrics` de l'API toutes les 15s |
| `grafana` | Dashboard provisionné automatiquement, alimenté par Prometheus |

CI étendue (`.github/workflows/ci.yml`) d'un job `docker` : build de l'image, démarrage du
conteneur, test `/health`, publication conditionnelle sur GHCR (push sur `main` uniquement, via
`secrets.GITHUB_TOKEN`). **Cible de déploiement retenue : local/conteneurisé** — suffisant pour
un démonstrateur universitaire, documenté comme tel plutôt que de prétendre à une haute
disponibilité non implémentée.

**Bug réel trouvé et corrigé en testant la stack complète** : MLflow enregistre les chemins
d'artefacts en absolu, au format de la machine qui a entraîné les modèles
(`file:///C:/Users/.../mlruns/...`) — illisibles depuis un conteneur Linux. Une colonne
`storage_location`, distincte de `source` mais prioritaire pour la résolution par alias, a
nécessité une seconde correction. Un script dédié (`scripts/prepare_docker_mlflow_db.py`) génère
désormais une copie du registre dont les chemins sont réécrits vers le point de montage du
conteneur, sans jamais toucher au `mlflow.db` utilisé par le poste de développement. Après
correctif, la stack complète (5 conteneurs) a été démarrée et vérifiée en conditions réelles :
l'API charge effectivement le modèle de production, répond correctement sur tous les
points d'accès, Prometheus scrape l'API avec succès.

### 7.4 Monitoring technique et détection de dérive

**Surveillance technique** (D.1) : trois métriques Prometheus exposées par l'API
(`api_requests_total` par point d'accès/statut, `api_request_latency_seconds` en histogramme,
`api_missing_modality_total` par modalité), scrapées toutes les 15 secondes. Dashboard Grafana
provisionné automatiquement (datasource + 4 panels : débit par point d'accès/statut, latence
p95, taux d'erreur, taux de modalités manquantes) — vérifié avec du trafic réel généré pendant
les tests (requêtes comptabilisées correctement dans Prometheus, panels affichés dans Grafana).
Aucune donnée personnelle brute dans les logs (cohérent avec le constat du §8.3 : aucune des
modalités n'en est une).

**Détection de dérive** (D.2, `src/monitoring/drift_scenario.py`) : réutilise
`scripts/detect_drift.py` de la Tâche 3 (test de Kolmogorov-Smirnov sur les features
numériques, écart de proportions pour le comté). Un scénario de 6 lots progressifs simule une
dérive météo croissante (décalage de température de 0 à 4°C, multiplicateur de pluie de 1,0 à
1,4) combinée à un taux de NDVI manquant croissant (0 à 70%) :

| Lot | Décalage température | NDVI manquant | RMSE (étiquettes disponibles) | Alerte KS |
|---|---|---|---|---|
| 0 | 0°C | 0% | 16,69 | Non |
| 1 | +0,5°C | 10% | — | **Oui** |
| 2 | +1,0°C | 20% | — | Oui |
| 4 | +2,5°C | 50% | 54,81 | Oui |
| 5 | +4,0°C | 70% | 39,33 (bruit) | Oui |

L'alerte se déclenche correctement dès le premier lot dérivé, et le RMSE réel grimpe nettement
jusqu'au lot 4. **Limite honnêtement documentée** : le test de dérive sur les prédictions
déclenche un signal dès le lot 0 (sans dérive appliquée) pour une raison architecturale (tous
les comtés de production sont "inconnus" par construction du split par entité), pas une vraie
dérive — annotée explicitement dans la sortie (`caveat_prediction_drift`) plutôt que présentée
comme une alarme brute.

**Boucle de réentraînement champion/challenger** (D.3, `src/monitoring/retrain_loop.py`) : un
challenger (même architecture `fusion_retenue_optimized`, 3 graines) est entraîné sur train+val
combinés (simulant l'arrivée de nouvelles données, avec son propre vocabulaire de comtés, plus
riche que celui du champion) et comparé au champion sur le test tenu à l'écart ; promotion
(déplacement de l'alias `production`) si l'amélioration dépasse une marge de 1,0 bu/acre
(choisie sous la demi-largeur de l'IC bootstrap du champion, ~3,2, mais au-dessus de 0 pour ne
pas promouvoir sur du seul bruit d'entraînement). **Démontré en conditions réelles** : champion
à 15,8643 RMSE ; challenger sur 3 graines [21,3434 ; 14,1331 ; 14,6884], meilleure graine
14,1331, amélioration 1,7313 > marge, **promotion déclenchée**, créant une nouvelle version du
registre et déplaçant l'alias `production` — annulée manuellement ensuite pour rester cohérent
avec les analyses détaillées de la Tâche 5, toutes conduites sur la version de champion initiale (annoté
explicitement dans `reports/retrain_loop.json`). En conditions réelles de production (hors
démonstration pédagogique), cette nouvelle version serait restée active sans aucune action
manuelle ni redéploiement de code.

<div style="page-break-after: always;"></div>

## 8. IA responsable

### 8.1 Model card et data card mises à jour

La model card (`docs/MODEL_CARD.md`, rédigée selon Mitchell et al., *Model Cards for Model
Reporting*, FAT* 2019) et la data card (`docs/DATA_CARD.md`) ont été mises à jour pour les
conditions de déploiement et de surveillance introduites par la Tâche 6, en plus de leur contenu
déjà établi en Tâches 3 et 5 :

- **Model card** : nouvelle section "Conditions de déploiement et de surveillance" (service,
  points d'accès, performance mesurée, seuils de dérive avec leur limite assumée, boucle de
  promotion et sa marge justifiée, procédure de rollback) et nouvelle section "Risques liés au
  déploiement" (détaillée §8.2 ci-dessous), en complément des sections déjà existantes (usage
  prévu, performances, robustesse, limites connues).
- **Data card** : nouvelle section "Données personnelles" (§8.3, §2.4), en complément des
  sections déjà existantes (sources, problèmes réels détectés, biais et limites).

Les deux documents restent des documents vivants, mis à jour à chaque tâche plutôt que rédigés
une seule fois en fin de projet — cohérent avec la pratique recommandée pour ce type de
documentation.

### 8.2 Analyse des risques

| Risque | Description | Mitigation documentée |
|---|---|---|
| Usage abusif | Une prédiction présentée comme certaine pourrait influencer une décision agricole réelle (assurance, financement) sans en avoir la fiabilité statistique | IC bootstrap exposé dans la réponse API plutôt qu'un score de confiance arbitraire ; usage prévu limité au démonstrateur pédagogique, explicité dans la model card |
| Biais géographique/temporel | Seul l'Iowa est couvert, sur 3 années récentes ; aucune garantie de transférabilité | Documenté explicitement comme limite, pas caché |
| Confiance excessive dans l'API | L'intervalle de confiance est global (jeu de test), pas recalculé par requête | Documenté dans la model card, section risques de déploiement |
| Fausse alerte de dérive | Le test de dérive sur les prédictions signale un faux positif architectural dès le premier lot | Annoté explicitement dans la sortie du scénario de dérive (§7.4) |
| Promotion automatique mal calibrée | Une marge de promotion non validée statistiquement pourrait faire osciller le modèle de production | Marge documentée comme choix assumé, à revoir avec plus de cycles observés |
| Disponibilité | Un seul conteneur API, pas de réplication | Documenté comme limite d'un démonstrateur, pas d'un service de production à fort trafic |

### 8.3 Données personnelles

Détaillé section 2.4 : aucune des trois modalités utilisées n'est une donnée personnelle au sens
de la loi tunisienne n°2004-63 ni du RGPD — comparaison tabulaire complète dans la data card.
Conséquence pour le monitoring (§7.4) : les logs techniques (Prometheus) n'exposent que des
métriques agrégées (compteurs de requêtes, histogrammes de latence) — jamais le contenu brut
d'une requête de prédiction — un choix de conception cohérent avec ce constat, même en l'absence
d'obligation légale applicable ici.

### 8.4 Conséquences d'erreur et limites à communiquer

Une erreur de prédiction de ce modèle n'a, dans son usage actuel (démonstrateur pédagogique),
aucune conséquence directe. **Si le service était réutilisé dans un contexte réel** (conseil
agricole, assurance récolte), les conséquences d'une erreur dépendraient fortement du comté
interrogé : l'analyse d'erreurs (§6.1) montre que les comtés rares ou aux conditions climatiques
atypiques (GREENE, CARROLL) concentrent les plus grosses erreurs, dans les deux sens. Limites à
communiquer explicitement à tout utilisateur potentiel : le modèle n'a jamais vu de comté en
dehors de son entraînement d'une façon généralisable (§5.2), la météo d'entrée reste une
simplification à l'échelle de l'État entier, et l'intervalle de confiance fourni par l'API est
global (jeu de test), pas recalculé par requête individuelle.

### 8.5 Schéma d'architecture complet et README final

`docs/figures/architecture_mlops_complete.png` (reproduit §3) illustre la chaîne complète
collecte -> DataOps -> entraînement -> registre -> API -> monitoring -> réentraînement, avec la
boucle de retour explicite (une promotion réussie déplace l'alias consommé par l'API, sans
redéployer de code). `README.md` a été mis à jour pour couvrir l'intégralité du projet (Tâches 3
à 6), avec les commandes réelles de chaque étape.

<div style="page-break-after: always;"></div>

## 9. Bilan critique et répartition du travail

### 9.1 Ce qui a bien fonctionné

- Une méthodologie de vérification systématique (exécution réelle, jamais de résultat supposé)
  a permis de trouver et corriger **cinq bugs réels** à des étapes très différentes du projet
  (données, modèle, infrastructure), chacun documenté avec sa cause racine plutôt qu'un simple
  contournement.
- L'architecture FiLM+GMU, bien que n'apportant pas de gain de RMSE brut mesurable au premier
  abord (Tâche 4), s'est révélée être le bon choix une fois l'évaluation approfondie (Tâche 5) :
  robustesse aux modalités manquantes, généralisation sous décalage temporel, et quasi-parité de
  RMSE après optimisation des hyperparamètres.
- La chaîne complète (collecte -> entraînement -> registre -> API -> monitoring -> réentraînement)
  fonctionne réellement de bout en bout, vérifiée par exécution (pas seulement par relecture de
  code), y compris la boucle de promotion champion/challenger démontrée en conditions réelles.

### 9.2 Limites assumées

- Le volume de données reste modeste (267 lignes, 3 années, ~99 comtés) : les intervalles de
  confiance bootstrap sont larges, et les tests de Wilcoxon (n=5 graines appariées) ne peuvent
  structurellement jamais atteindre la significativité à 5% — l'évidence repose sur la
  cohérence entre plusieurs méthodes (IC, ablation, robustesse), pas sur un seul test.
- La granularité météo (un seul point pour tout l'État) reste la principale fragilité du
  système, retrouvée dans plusieurs analyses indépendantes (sensibilité au bruit, décalage
  temporel) — une amélioration de données serait plus impactante que tout réglage de modèle.
- L'anomalie NDVI (valeurs dupliquées entre comtés) n'a pas été totalement résolue dans le temps
  imparti ; elle est surveillée par un test de qualité dédié plutôt que cachée.
- Les résultats de robustesse et d'explicabilité de la Tâche 5 n'ont pas été re-vérifiés
  numériquement sur la configuration optimisée du modèle final (seule l'ablation de masquage du
  comté l'a été) — limite assumée explicitement, piste pour une itération future.
- Le service déployé n'a pas de haute disponibilité (un seul conteneur API) — adapté à un
  démonstrateur, pas à un usage de production à fort trafic.

### 9.3 Répartition du travail

Le projet a été mené en binôme (Khedimi Yassine & Riahi Fedi), avec une collaboration continue
sur l'ensemble des six tâches plutôt qu'un découpage strict par partie : conception de
l'architecture, implémentation, diagnostic des bugs réels, rédaction des rapports et préparation
de la soutenance ont fait l'objet d'allers-retours conjoints tout au long du projet.

<div style="page-break-after: always;"></div>

## 10. Annexes

### 10.1 Chronologie des bugs réels trouvés et corrigés

Cinq bugs réels, chacun diagnostiqué par exécution et corrigé avec une cause racine identifiée
(pas un simple contournement) :

| Tâche | Bug | Cause racine | Correctif |
|---|---|---|---|
| 3 | Pseudo-comté agrégé NASS dans le rendement | L'API USDA regroupe les petits comtés sous une ligne `"OTHER (COMBINED) COUNTIES"` | Filtrage explicite, log dédié |
| 3 | Valeurs NDVI identiques entre comtés | Non élucidée (hypothèses d'échelle testées et écartées) | Surveillance continue par test de qualité, non résolu |
| 4 | RMSE instable (65,7 ± 20,5) sur `fusion_retenue` | Embedding "comté inconnu" jamais mis à jour pendant l'entraînement (100% des comtés de test sont inconnus) | *County UNK dropout* : remplace aléatoirement un indice de comté réel par l'indice inconnu à l'entraînement |
| 5 | RMSE aberrant (~10^8) sous décalage temporel | Écart-type météo quasi nul au sein d'une seule année (un point par État), division par (presque) zéro | Plancher d'écart-type inter-années dans la normalisation |
| 6 | API incapable de charger le modèle en conteneur | Chemins d'artefacts MLflow absolus (format hôte Windows), illisibles depuis un conteneur Linux ; colonne `storage_location` prioritaire non réécrite au premier essai | Script dédié générant une copie du registre aux chemins réécrits pour le point de montage du conteneur |

### 10.2 Rapports et documents complets

| Document | Contenu |
|---|---|
| `docs/rapport/rapport.pdf` | Rapport Tâche 3 (pipeline DataOps détaillé, étude de fusion complète) |
| `docs/rapport/rapport_tache4.pdf` | Rapport Tâche 4 (implémentation, entraînement, résultats complets) |
| `docs/rapport/rapport_tache5.pdf` | Rapport Tâche 5 (évaluation rigoureuse, Optuna, ablations, robustesse, explicabilité, galerie d'exemples) |
| `docs/DATA_CARD.md` | Data card complète (sources, licences, prétraitements, reproduction de la collecte) |
| `docs/MODEL_CARD.md` | Model card complète (usage, performances, robustesse, risques, conditions de déploiement) |
| `docs/partie_B_fusion.md` | Étude bibliographique complète (9 mécanismes de fusion, tableau comparatif à 7 critères) |
| `docs/justification_outils.md` | Justification détaillée de chaque outil retenu |
| `docs/plan_demo_T5.md` | Script de démonstration (Tâche 5) |
| `reports/model_selection.json`, `reports/retrain_loop.json`, `reports/drift_scenario.json`, `reports/api_performance.json` | Sorties brutes des analyses citées dans ce rapport |

### 10.3 Reproduire le projet de bout en bout

```bash
git clone <url-du-depot> && cd "Deep_learning project"
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt
dvc pull                       # recupere data/ depuis le remote local
make pipeline                  # DataOps complet (Tache 3)
make optimize && make model-select   # optimisation + enregistrement MLflow (Tache 5)
make docker-prepare-db && make docker-up   # service complet conteneurise (Tache 6)
```

Détail complet des identifiants nécessaires à la collecte réelle (USDA NASS, Google Earth
Engine) et de toutes les commandes : `README.md`.

### 10.4 Structure du dépôt (résumé)

```
configs/   parametres + une config par variante/ablation/optimisation de modele
data/      donnees (DVC) ; models/ checkpoints ; mlruns/ mlflow.db registre MLflow
src/       ingestion, validation, preprocessing, alignment, data, models, evaluation,
           optimization, serving (API), monitoring (derive/reentrainement)
tests/     qualite donnees, modele, API/serving
docs/      rapports, model/data card, diagrammes, enonces des taches
scripts/   detection de derive, benchmark API, diagrammes, rapports PDF
app/       dashboard Streamlit + demo de prediction
docker/    Dockerfile MLflow, config Prometheus, provisioning Grafana
```

### 10.5 Glossaire

| Terme | Définition |
|---|---|
| RMSE | Racine de l'erreur quadratique moyenne — métrique principale de régression, même unité que la variable prédite (bu/acre ici) |
| FiLM | *Feature-wise Linear Modulation* — une variable de conditionnement (le comté) apprend deux vecteurs qui modulent (échelle + décalage) une autre représentation |
| GMU | *Gated Multimodal Unit* — porte apprise (sigmoïde) qui pondère la contribution de chaque modalité, exemple par exemple |
| Modality dropout | Masquage aléatoire d'une modalité pendant l'entraînement, pour habituer le réseau à fonctionner sans elle |
| County UNK dropout | Remplacement aléatoire, à l'entraînement, de l'indice réel d'un comté par un token "comté inconnu" — entraîne ce token hors-vocabulaire à être utilisable |
| Valeur de Shapley | Contribution marginale moyenne d'une modalité à la prédiction, calculée sur tous les sous-ensembles possibles de modalités |
| Alias MLflow (`production`) | Pointeur nommé vers une version précise du registre de modèles ; le déplacer suffit à changer le modèle servi, sans redéployer de code |
| Champion / challenger | Modèle actuellement en production (champion) comparé à un modèle nouvellement entraîné (challenger) ; promotion si l'amélioration dépasse une marge justifiée |
| Dérive (*drift*) | Changement de la distribution des données de production par rapport aux données d'entraînement, détecté ici par test de Kolmogorov-Smirnov |
| Split par entité | Découpage train/val/test par comté (une entité n'apparaît que dans un seul ensemble), pour éviter toute fuite d'identité |

### 10.6 Références bibliographiques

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
10. J. Adebayo et al., « Sanity Checks for Saliency Maps », NeurIPS, 2018.
11. M. Hessel, L. Lee, « Shapley Interaction Residuals for Feature Interaction Analysis »
    (EMAP, interactions d'ordre supérieur), 2020.
12. N. Neverova et al., « ModDrop: Adaptive Multi-modal Gesture Recognition », IEEE TPAMI, 2016.
13. W. Wang, D. Tran, M. Feiszli, « What Makes Training Multi-Modal Classification Networks
    Hard? », CVPR, 2020.
