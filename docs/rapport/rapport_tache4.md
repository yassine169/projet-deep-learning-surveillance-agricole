<div class="title-page">
<h1>Tâche 4 — Implémentation et entraînement des modèles multimodaux</h1>
<h3>Projet 7 — Surveillance agricole par télédétection</h3>
<p><strong>Khedimi Yassine &amp; Riahi Fedi</strong> — ING5 Data Science &amp; IA, SESAME</p>
</div>

<div style="page-break-after: always;"></div>

## 1. Introduction

La Tâche 3 a produit un pipeline DataOps reproductible (rendement du maïs par comté de l'Iowa,
météo, NDVI — tous collectés réellement) et une architecture de fusion argumentée (FiLM + GMU
conditionnée par le comté). La Tâche 4 passe à l'implémentation : charger les données pour
l'apprentissage, entraîner des baselines unimodales et une fusion simple, entraîner
l'architecture retenue, tracer toutes les expériences dans MLflow, et comparer les modèles sur
un même protocole.

**Résultat principal, annoncé dès l'introduction par souci de clarté** : sur ce jeu de données,
**la fusion n'apporte pas de gain mesuré** par rapport au meilleur modèle unimodal (météo seule).
Ce résultat négatif est établi rigoureusement (3 graines, ablations, analyse de la cause) plutôt
que dissimulé — conformément à ce que l'énoncé autorise explicitement. Une cause technique
précise a cependant été identifiée et corrigée en cours de route (section 4.4), et l'architecture
retenue reste nettement plus robuste à une modalité manquante que la fusion simple (section 6).

<div style="page-break-after: always;"></div>

## 2. Partie A — Chargement des données pour l'apprentissage

### 2.1 Dataset multimodal

`src/data/dataset.py` implémente `MultimodalDataset`, qui lit directement
`data/processed/{train,val,test}.csv` produits par le pipeline de la Tâche 3 — **aucun nouveau
découpage, aucun prétraitement dupliqué**. Pour chaque échantillon, elle renvoie un dictionnaire
`{"inputs": {...}, "mask": {...}, "y": ...}` avec une entrée par modalité demandée
(`county`, `weather`, `ndvi`) et un masque de présence associé.

La normalisation des variables continues réutilise telle quelle
`data/processed/normalization_stats.json` (calculée **sur le train seul** en Tâche 3) — pas de
nouveau calcul de moyenne/écart-type ici, pour ne jamais faire fuiter d'information de
val/test vers le train.

### 2.2 Fonction collate

`collate_fn` empile les tenseurs par modalité. Nos modalités sont déjà de taille fixe (2 valeurs
météo, 7 valeurs NDVI, 1 indice de comté) : pas de séquence à padder. La fonction reste le point
unique où un vrai padding serait ajouté si une modalité à longueur variable était introduite plus
tard (ex. une vraie série temporelle journalière).

### 2.3 Augmentations

**Non appliquées.** Nos modalités sont des agrégats numériques de faible dimension (pas
d'image/texte/audio) : les augmentations classiques (recadrage, bruit sur spectrogramme...) n'ont
pas de sens direct ici. Le seul mécanisme de perturbation à l'entraînement est le *modality
dropout* (section 5.3), qui joue un rôle analogue (robustesse) sans être une "augmentation" au
sens strict.

### 2.4 Découpage

Exclusivement celui de la Tâche 3 (`data/processed/{train,val,test}.csv`, découpage **par
comté**). Aucun nouveau découpage dans `src/train.py` ou `src/evaluate.py`.

### 2.5 Mise en cache des représentations

**Non applicable** : nos encodeurs ne sont pas pré-entraînés/figés (ce sont de petits MLP/
embeddings entraînés de zéro, section 4), donc il n'y a pas d'embeddings coûteux à pré-calculer
et mettre en cache — contrairement à un encodeur CNN/Transformer pré-entraîné figé.

### 2.6 Un problème réel découvert à cette étape : le vocabulaire de comtés

Le découpage par comté de la Tâche 3 (délibérément choisi pour éviter toute fuite) implique que
**les comtés de train, validation et test sont entièrement disjoints**. Un embedding de comté
appris sur le train est donc, par construction, inutile pour un comté de val/test jamais vu.
`build_county_vocab()` construit le vocabulaire **uniquement à partir du train**, et réserve
l'indice 0 à un token `"comté inconnu"` utilisé pour tout comté absent de ce vocabulaire — ce qui
couvre systématiquement 100% des comtés de validation/test. Les conséquences de ce choix sur
l'architecture retenue sont analysées en détail section 4.4 et 6.

<div style="page-break-after: always;"></div>

## 3. Partie B — Modèles de référence (baselines)

Trois baselines unimodales (une par modalité disponible) et une fusion simple, toutes entraînées
avec exactement le même protocole, les mêmes données et la même métrique que le modèle retenu :

| Baseline | Modalité(s) | Encodeur |
|---|---|---|
| `unimodal_weather` | météo (2 continues) | MLP `2->16->16` |
| `unimodal_ndvi` | NDVI (7 continues, mensuel) | MLP `7->16` |
| `unimodal_county` | comté (catégoriel) | Embedding `d=8` |
| `fusion_simple` | comté + météo + NDVI | encodeurs ci-dessus, **concaténation brute** (sans FiLM/GMU) |

Nos modalités étant tabulaires (pas d'image/texte/audio), les encodeurs envisageables dans
l'énoncé (ResNet, BERT, wav2vec...) ne s'appliquent pas ici — conformément au choix déjà
argumenté en Tâche 3 (§B.2.4 : volume trop faible pour des encodeurs lourds, modalités déjà
agrégées en petits vecteurs).

<div style="page-break-after: always;"></div>

## 4. Partie C — Implémentation du modèle de fusion retenu

### 4.1 Architecture modulaire

```
src/models/
  encoders/   county.py (embedding), weather.py (MLP), ndvi.py (MLP)
  fusion/     concat.py (baseline), late.py (bonus, fusion tardive), film_gmu.py (retenue)
  heads/      regression.py (tete MLP, regression du rendement)
  multimodal.py   assemble le tout depuis configs/models/<variante>.yaml
```

Changer d'encodeur, de fusion, ou de combinaison de modalités = changer un fichier
`configs/models/*.yaml`, jamais le code d'entraînement. Les 5 variantes de ce rapport sont 5
fichiers de config distincts utilisant le même `MultimodalModel`.

### 4.2 Implémentation fidèle à la Tâche 3

Le module `film_gmu.py` réimplémente, dans la nouvelle organisation modulaire, exactement
l'architecture décrite dans `docs/partie_B_fusion.md` (§B.3) : le comté module, via FiLM, les
représentations météo et NDVI ; une porte GMU pondère ensuite leur combinaison. **Écart par
rapport à la Tâche 3** : le code vivait auparavant dans un unique fichier
`src/fusion/fusion_module.py` ; il a été **migré et éclaté** dans `src/models/` pour respecter
l'architecture modulaire exigée par cette tâche (C.1). Aucune équation n'a changé.

### 4.3 Stratégie d'apprentissage

Pas d'encodeur pré-entraîné à figer/dégeler (tous les encodeurs sont de petits réseaux entraînés
de zéro, cohérent avec le faible volume de données). Deux groupes de taux d'apprentissage
différenciés sont néanmoins utilisés, comme demandé (C.2.2) : un pour les encodeurs, un pour le
module de fusion + la tête (`lr_encoders`/`lr_fusion` dans `configs/params.yaml`, tous deux à
0.01 par défaut — un réglage raisonnable, pas une recherche systématique, hors périmètre de
cette tâche).

### 4.4 Modalités manquantes — et un vrai bug trouvé et corrigé

Le masque de présence est géré nativement (mis à zéro avant encodage, §2.1). Un *modality
dropout* (probabilité 0.3 par défaut) masque aléatoirement le NDVI à l'entraînement pour
`fusion_retenue`, pour la robustesse à de vraies absences futures (nuages).

**Un problème plus profond a été découvert en pratique, pas anticipé sur le papier** : la
première exécution de `fusion_retenue` donnait un RMSE de test **65,7 ± 20,5** (bu/acre) —
bien pire et beaucoup plus instable que `fusion_simple` (16,9 ± 0,7) sur les mêmes données.
Diagnostic : l'indice "comté inconnu" (§2.6), utilisé pour **100% des exemples de
validation/test**, n'était **jamais sélectionné pendant l'entraînement** (chaque ligne de train
a son propre indice réel) — son embedding restait donc à son initialisation aléatoire, jamais
mis à jour par la descente de gradient. FiLM l'utilisait tel quel comme variable de
modulation, injectant un bruit d'initialisation aléatoire dans les représentations météo/NDVI à
chaque graine, d'où l'instabilité observée.

**Correctif appliqué** : un *"county UNK dropout"* (`county_unk_dropout: 0.3`) remplace,
aléatoirement et uniquement à l'entraînement, l'indice réel d'un comté par l'indice "inconnu" —
une technique standard pour entraîner un token hors-vocabulaire. Après correctif,
`fusion_retenue` passe à un RMSE de test **16,5 ± 0,1** (stable et comparable à `fusion_simple`),
confirmé par ré-entraînement complet (section 6). Ce correctif a été appliqué uniformément à
toutes les variantes utilisant le comté (`unimodal_county`, `fusion_simple`, `fusion_retenue`)
pour garder le protocole comparable.

### 4.5 Déséquilibre entre modalités

L'ablation (section 6, Partie E) montre directement si une modalité domine : chez
`fusion_simple`, masquer la météo dégrade le RMSE de +129 (domination quasi totale), contre
seulement +5 chez `fusion_retenue` — la porte GMU réduit concrètement cette domination plutôt
que de la cacher.

### 4.6 Déséquilibre des classes

**Non applicable** : la tâche est une régression (rendement continu), pas une classification.

### 4.7 Tests unitaires du modèle (C.3)

Quatre tests ajoutés dans `tests/test_models.py`, remplaçant les anciens tests Tâche 3 liés à
l'ancien `fusion_module.py` (désormais supprimé après migration) :

- **Dimensions** : passe avant sur un vrai batch du DataLoader, forme de sortie vérifiée.
- **Modalité manquante** : passe avant avec NDVI masqué, prédiction différente, pas de NaN.
- **Sur-apprentissage d'un batch** : 200 itérations sur un seul batch, perte divisée par plus de
  10 — vérifie que le modèle peut effectivement apprendre (pas un bug d'implémentation figé).
- **Reproductibilité** : même graine (CPU) -> même sortie ; graine différente -> sortie différente.

<div style="page-break-after: always;"></div>

## 5. Partie D — Entraînement reproductible et suivi d'expériences

### 5.1 Intégration au pipeline

Trois nouveaux groupes d'étapes ajoutés à `dvc.yaml`, en `foreach` sur les 5 variantes
(`configs/params.yaml: train.variants`) :

```
train@<variante>     -> models/<variante>/model.pt + reports/train_<variante>_seeds.json
evaluate@<variante>  -> reports/metrics_<variante>.json + reports/plots/<variante>_*.png
analyze_results       -> reports/results_table.csv + reports/results_analysis.json
```

`make pipeline` (= `dvc repro`) exécute désormais l'intégralité Tâche 3 + Tâche 4 en une seule
commande, et ne rejoue que les étapes dont une dépendance (code, données, config modèle) a
changé — vérifié concrètement lors du correctif de la section 4.4 (seules les 3 variantes
utilisant le comté ont dû être ré-entraînées).

### 5.2 Bonnes pratiques d'entraînement

- Graines fixées (`src/common/seeding.py`, déjà utilisé en Tâche 3) : Python, NumPy, PyTorch.
- Sélection du modèle **sur la validation uniquement** (RMSE), arrêt anticipé (patience 30
  époques), sauvegarde du meilleur point de contrôle (pas le dernier).
- Le test n'est évalué **qu'une fois par graine finale**, jamais pendant la recherche
  d'hyperparamètres (il n'y en a pas eu — un seul réglage raisonnable, hors périmètre T4).
- Pas de GPU disponible : entraînement CPU, pas de précision mixte ; les modèles sont petits
  (609 à 3 313 paramètres), chaque époque prend 0,02 à 0,13 s.
- Logs structurés par époque (perte train, RMSE validation, temps) — `logs/train.log` et MLflow.

### 5.3 Suivi d'expériences (MLflow)

Chaque graine de chaque variante est une *run* MLflow distincte (`sqlite:///mlflow.db`,
expérience `projet7_surveillance_agricole`), avec :

- **Paramètres** : modalités, type de fusion, taux de modality dropout, graine, époques max,
  patience, taille de batch, taux d'apprentissage.
- **Traçabilité** : hash du commit Git courant et hash de `dvc.lock`, enregistrés comme tags.
- **Métriques** : perte d'entraînement et RMSE/R² de validation à **chaque époque**, puis RMSE/R²
  finaux de test.
- **Artefacts** : le fichier de configuration du modèle.
- **Tags** : `model_type` (nom de la variante).

Consultable via `make mlflow-ui-setup` (une fois) puis `make mlflow-ui` -> `http://localhost:5000`.

**Un second problème, plus profond, découvert en préparant la démo de ce suivi** : installer le
paquet complet `mlflow` (nécessaire pour l'interface web — `mlflow-skinny`, utilisé pour
l'entraînement, n'embarque **aucun fichier HTML/JS** de l'interface, contrairement à ce que
suggérait l'erreur initiale "flask/waitress manquant") dans l'environnement principal **casse
PyTorch sous Windows** (`OSError: [WinError 1114]` au chargement de `torch/lib/c10.dll`).
Diagnostic par isolement systématique (`import torch` seul : OK ; `import mlflow; import torch` :
crash) : le coupable exact est `pyarrow`, une dépendance transitive du paquet complet `mlflow`, qui
entre en conflit de DLL natives avec PyTorch sur Windows. **Correctif** : `mlflow` complet est
isolé dans un second environnement virtuel dédié, `.venv-mlflow-ui/` (`requirements-mlflow-ui.txt`),
qui ne contient **jamais** PyTorch — donc jamais ce conflit. L'environnement principal (`.venv`)
garde `mlflow-skinny`, suffisant pour tracer les expériences pendant l'entraînement. Documenté dans
`README.md` et le `Makefile` (cibles `mlflow-ui-setup`/`mlflow-ui`).

### 5.4 Intégration continue

`.github/workflows/ci.yml` exécute désormais, à chaque push, un **entraînement de fumée** : la
configuration de CI force `train.epochs: 1`, `train.patience: 1`, `train.seeds: [42]` (une seule
époque, une seule graine, sur l'échantillon réduit déjà utilisé pour le reste du pipeline) — en
plus des tests du modèle (`tests/test_models.py`, inclus dans la suite pytest complète). Objectif
assumé : détecter une régression de code, pas mesurer une performance.

**Un vrai échec CI rencontré et corrigé** : après l'ajout de l'entraînement de fumée, le pipeline
CI échouait (`exit code 255`, 4 tests de `tests/test_models.py` en échec). Diagnostiqué en
**reproduisant exactement l'environnement CI en local** (mode `sample` d'une seule année, mêmes
paramètres d'entraînement réduits) plutôt qu'en devinant depuis les logs : avec un seul échantillon
dans le split train, la variable météo a une **variance nulle** -> la normalisation
`(x - moyenne) / écart-type` divise par zéro -> `NaN` qui se propage dans tout le modèle.
**Correctif** : un epsilon (`1e-8`) ajouté au dénominateur dans `_normalize()`
(`src/data/dataset.py`), sans aucun effet sur les résultats en mode réel (écart-type non-nul en
pratique) — revérifié après coup en restaurant le mode réel (mêmes RMSE qu'avant, ex. 16,48 pour
`fusion_retenue`) pour s'assurer que le correctif n'a rien changé au résultat de la section 6.2.

<div style="page-break-after: always;"></div>

## 6. Partie E — Résultats et analyse

### 6.1 Métrique principale

**RMSE** (racine de l'erreur quadratique moyenne, en bu/acre — même unité que le rendement,
directement interprétable) comme métrique principale ; **R²** (part de variance expliquée) comme
métrique secondaire. Choix justifié par la nature du problème : une régression sur une variable
continue, pas une classification (pas de déséquilibre de classes à gérer).

### 6.2 Tableau comparatif (moyenne ± écart-type sur 3 graines, test)

| Modèle | Modalités | RMSE (principale) | R² (secondaire) | Nb paramètres | Temps/époque |
|---|---|---|---|---|---|
| Unimodal météo | météo | **14,37 ± 0,09** | 0,505 ± 0,006 | 609 | 0,076 s |
| Unimodal NDVI | ndvi | 25,08 ± 0,63 | -0,51 ± 0,08 | 417 | 0,088 s |
| Unimodal comté | comté | 20,49 ± 0,01 | -0,01 ± 0,00 | 721 | 0,019 s |
| Fusion simple | comté+météo+ndvi | 15,94 ± 1,40 | 0,39 ± 0,10 | 1 681 | 0,127 s |
| **Fusion retenue** | comté+météo+ndvi | 16,48 ± 0,11 | 0,35 ± 0,01 | 3 313 | 0,123 s |

### 6.3 Analyse (questions posées par l'énoncé)

**La fusion apporte-t-elle un gain par rapport au meilleur modèle unimodal ?** **Non.** Le
modèle météo seule (RMSE=14,37) est le **meilleur modèle du tableau**, devant les deux fusions.
L'écart entre `fusion_retenue` (16,48) et météo seule (14,37) est de +2,11 — supérieur à la somme
de leurs écarts-types (0,195) : la différence est donc notable, pas du bruit entre graines.
**C'est un résultat négatif, mais rigoureusement établi** (3 graines, écart-types calculés,
analyse de cause menée).

**La fusion retenue fait-elle mieux que la fusion simple ? Le surcoût est-il justifié ?** Les
RMSE sont proches (16,48 vs 15,94, écart de 0,54 — du même ordre que la variabilité entre
graines, 1,50 combinée) : **pas de différence significative en précision pure**. En revanche,
`fusion_retenue` coûte +1 632 paramètres (+97%) pour un temps d'époque comparable (-3%, donc pas
de surcoût de temps). Le surcoût en paramètres n'est **pas justifié par la précision seule**,
mais l'est par un autre critère, voir ci-dessous.

**Que se passe-t-il lorsqu'on masque une modalité au test ? Le modèle dépend-il d'une seule
modalité ?**

| Modalité masquée | Dégradation RMSE — `fusion_simple` | Dégradation RMSE — `fusion_retenue` |
|---|---|---|
| Comté | +2,59 | +0,00 |
| Météo | **+129,41** | **+5,02** |
| NDVI | +24,84 | +0,60 |

`fusion_simple` **dépend presque entièrement de la météo** (sa perte la rend quasi inutilisable,
RMSE passant à 146). `fusion_retenue` est **beaucoup plus robuste** à n'importe quelle modalité
manquante — conséquence directe du *modality dropout* à l'entraînement (§4.4) et de la porte
GMU, qui apprend à ne pas tout miser sur une seule source. **C'est le vrai bénéfice de
l'architecture retenue** : pas une meilleure précision brute, mais une robustesse structurelle
aux absences de modalité — pertinent vu que le NDVI réel peut manquer (nuages, Tâche 3) et que la
météo reste pour l'instant une simplification peu fiable (un seul point pour tout l'État,
Tâche 3 §DATA_CARD).

**Les courbes d'apprentissage montrent-elles du sur/sous-apprentissage ?** Une analyse
automatique (`src/analyze_results.py`) compare la tendance de la perte d'entraînement et du RMSE
de validation sur les 30% derniers épisodes de chaque meilleure graine. Seul `unimodal_county`
montre un signal de sur-apprentissage (perte train en baisse, RMSE validation en légère hausse en
fin d'entraînement) — atténué en pratique par la sauvegarde du **meilleur** point de contrôle
(pas le dernier), donc sans impact sur le modèle réellement déployé. Les autres variantes ne
montrent pas de divergence train/validation notable.

### 6.4 Figures générées

`reports/plots/comparison_rmse.png` (comparaison des 5 modèles), et par variante :
`*_learning_curve.png`, `*_pred_vs_actual.png`, `*_residuals.png`.

### 6.5 Au-delà du minimum demandé (bonus Tâche 4)

| Bonus | Ce qui a été fait |
|---|---|
| **Baselines** | 3 baselines unimodales livrées (comté, météo, NDVI) au lieu du minimum habituel de 2 — pour pouvoir isoler la contribution de **chaque** modalité individuellement, pas seulement "unimodal vs fusion". |
| **Fusion tardive** | Deux implémentations de fusion fournies (`src/models/fusion/concat.py` **et** `late.py`), alors qu'une seule était requise — `late.py` (`produces_final_output=True`) permet de comparer fusion précoce/intermédiaire (comté module météo/NDVI avant la tête) à une fusion tardive (chaque modalité produit sa propre prédiction, combinées ensuite). |
| **Graphiques** | 4 figures par variante (`learning_curve`, `pred_vs_actual`, `residuals`) + 1 figure comparative globale (`comparison_rmse.png`), générées automatiquement par `dvc repro` — au-delà du simple tableau de métriques demandé. |
| **Détection automatique de sur-apprentissage** | `src/analyze_results.py: detect_overfitting()` compare automatiquement la tendance perte train / RMSE validation sur les 30% derniers épisodes de chaque variante, plutôt que de se fier à une lecture visuelle manuelle des courbes. |
| **Traçabilité renforcée dans MLflow** | Hash du commit Git **et** hash de `dvc.lock` enregistrés comme tags à chaque run, pour retrouver exactement quelle version du code et des données a produit un résultat donné — non demandé explicitement par l'énoncé. |
| **Diagnostic réel du conflit MLflow/PyTorch** | Isolation systématique par imports successifs jusqu'au coupable exact (`pyarrow`), plutôt qu'un simple contournement — voir §5.3. |
| **CI étendue à l'entraînement** | Le smoke-training (§5.4) et ses 4 tests de modèle tournent à chaque push, pas seulement en local — un vrai bug (division par zéro) a été détecté **par la CI elle-même**, pas anticipé sur le papier. |

<div style="page-break-after: always;"></div>

## 7. Pistes pour la Tâche 5

- **Investiguer plus avant la généralisation du comté** : le découpage par entité (Tâche 3,
  délibéré contre la fuite) rend structurellement impossible l'apprentissage d'un effet de
  comté spécifique généralisable ; une piste serait de remplacer l'identité du comté par des
  **caractéristiques de comté** (type de sol, drainage...) si de telles données étaient
  disponibles — un embedding appris sur des *features*, pas sur un simple identifiant, pourrait
  généraliser à de nouveaux comtés.
- **Améliorer la granularité météo** (un seul point pour tout l'Iowa aujourd'hui, Tâche 3) :
  c'est probablement la limite la plus directement actionnable, vu que la météo est déjà la
  modalité la plus informative.
- **Étude d'ablation plus poussée** (Tâche 5) : retirer FiLM seul, retirer GMU seul (pas
  seulement la fusion retenue vs simple en bloc), pour isoler la contribution de chaque
  mécanisme.
- **Explicabilité (XAI, Tâche 5)** : inspecter la valeur de la porte GMU par comté/année pour
  vérifier si elle reflète une vraie incertitude sur le NDVI (simulé/réel) ou un simple artefact
  d'entraînement.
- **Hyperparamètres** : un seul réglage raisonnable a été utilisé ici (hors périmètre T4) ; une
  recherche systématique (Tâche 5) pourrait réduire l'écart actuel entre fusion et météo seule.

## 8. Références

1. T. Baltrušaitis, C. Ahuja, L.-P. Morency, « Multimodal Machine Learning: A Survey and
   Taxonomy », IEEE TPAMI, 2019.
2. W. Wang, D. Tran, M. Feiszli, « What Makes Training Multi-Modal Classification Networks
   Hard? », CVPR, 2020.
3. X. Peng et al., « Balanced Multimodal Learning via On-the-fly Gradient Modulation », CVPR,
   2022.
4. N. Neverova et al., « ModDrop: Adaptive Multi-modal Gesture Recognition », IEEE TPAMI, 2016.
5. Documentation officielle : PyTorch (Dataset/DataLoader), MLflow Tracking, DVC (pipelines,
   metrics, foreach).
