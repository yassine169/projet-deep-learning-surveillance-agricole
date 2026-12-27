<div class="title-page">
<h1>Tâche 5 — Évaluation approfondie, optimisation et explicabilité</h1>
<h3>Projet 7 — Surveillance agricole par télédétection</h3>
<p><strong>Khedimi Yassine &amp; Riahi Fedi</strong> — ING5 Data Science &amp; IA, SESAME</p>
</div>

<div style="page-break-after: always;"></div>

## 1. Introduction

La Tâche 4 a produit 5 modèles entraînés (3 baselines unimodales, 2 fusions) avec un résultat
négatif honnête : la fusion n'apportait pas de gain mesuré sur un RMSE brut par rapport à la
météo seule. La Tâche 5 consolide ce travail : protocole d'évaluation statistiquement rigoureux
(bootstrap, Wilcoxon), optimisation équitable des hyperparamètres (Optuna), études d'ablation,
tests de robustesse, explicabilité (valeurs de Shapley au niveau modalité, importance par
permutation intra-modalité), et sélection argumentée du modèle final.

**Adaptations à notre projet** (justifiées en détail dans `docs/inputs/tache5_enonce.md`) : pas de
tâche de classification (régression pure du rendement), 3 modalités tabulaires (pas d'image/
texte/audio), SHAP par permutation plutôt que la librairie `shap` (évite un risque de conflit de
DLL Windows déjà rencontré avec mlflow/pyarrow en Tâche 4).

<div style="page-break-after: always;"></div>

## 2. Partie A — Protocole d'évaluation rigoureux

### 2.1 Variabilité

5 graines par variante (`configs/params.yaml: train.seeds`), contre 3 en Tâche 4 — conforme à la
recommandation explicite de l'énoncé.

### 2.2 Incertitude (bootstrap, IC 95%)

IC à 95% calculé par bootstrap (10 000 ré-échantillonnages) sur les prédictions de la **meilleure
graine** de chaque variante, sur le jeu de test (n=41) :

| Modèle | RMSE (point) | IC 95% RMSE | R² (point) | IC 95% R² |
|---|---|---|---|---|
| unimodal_weather | 14,23 | [11,76 ; 16,41] | 0,515 | [0,287 ; 0,621] |
| unimodal_ndvi | 24,21 | [19,31 ; 28,90] | -0,405 | [-1,058 ; 0,001] |
| unimodal_county | 20,48 | [16,90 ; 23,67] | -0,006 | [-0,198 ; 0,000] |
| fusion_simple | 15,98 | [13,46 ; 18,42] | 0,388 | [0,095 ; 0,534] |
| **fusion_retenue** | 16,68 | [14,10 ; 19,05] | 0,334 | [0,087 ; 0,438] |

**Note de lecture** : ce tableau utilise la meilleure graine (celle sauvegardée comme checkpoint),
donc les valeurs diffèrent légèrement de la moyenne sur 5 graines (tableau §6.2) — les deux
informations se complètent : la moyenne sur graines capture la variabilité d'entraînement, l'IC
bootstrap capture l'incertitude due à la taille du jeu de test (n=41, assez petit — IC larges).

### 2.3 Tests statistiques (Wilcoxon apparié par graine, n=5)

| Comparaison | RMSE moyen A vs B | Différence | p-value | Significatif à 5% |
|---|---|---|---|---|
| fusion_retenue vs unimodal_weather (meilleur unimodal) | 16,36 vs 14,36 | +1,996 | 0,0625 | Non |
| fusion_retenue vs fusion_simple | 16,36 vs 16,04 | +0,316 | 0,8125 | Non |

**Limite assumée** : avec n=5 graines appariées, le p le plus petit possible pour un test de
Wilcoxon bilatéral est déjà 0,0625 — strictement supérieur au seuil de 5%, **quel que soit
l'écart réel**. Le test ne peut donc jamais être "significatif" ici par construction ; il est
rapporté par souci de conformité méthodologique, mais l'évidence réelle vient de l'IC bootstrap
(§2.2) et de la comparaison écart-vs-écarts-types-combinés (déjà utilisée en Tâche 4). Les deux
pointent dans la même direction : météo seule devance la fusion, mais l'écart est du même ordre
de grandeur que la variabilité entre graines — un résultat négatif honnête, pas un bruit pur.

### 2.4 Analyse d'erreurs (fusion_retenue)

Les 8 pires prédictions du test partagent un point commun frappant : **GREENE** et **CARROLL**
apparaissent chacun deux fois (années différentes), avec des erreurs dans les deux sens (sur- et
sous-estimation) — signe d'un comportement **systématique par comté**, pas d'un bruit aléatoire
par ligne.

| Comté | Année | Réel | Prédit | Erreur |
|---|---|---|---|---|
| IOWA | 2020 | 151,1 | 184,2 | +33,1 |
| GREENE | 2021 | 220,5 | 191,1 | -29,4 |
| GREENE | 2020 | 153,8 | 181,2 | +27,4 |
| CARROLL | 2019 | 219,7 | 193,9 | -25,8 |
| CARROLL | 2020 | 150,6 | 175,2 | +24,6 |

Aucun des 41 exemples de test n'a de NDVI manquant (donc pas de lien direct avec cette anomalie
dans cet échantillon précis) — l'erreur élevée est plus probablement liée à la généralisation
d'un comté jamais vu à l'entraînement (le token "comté inconnu", §2.6 du rapport T4) combinée à
une météo à un seul point pour tout l'État, qui ne peut pas distinguer GREENE/CARROLL d'un autre
comté dans des conditions climatiques très différentes.

<div style="page-break-after: always;"></div>

## 3. Partie B — Optimisation des hyperparamètres (Optuna)

### 3.1 Espace de recherche et budget

Optuna (TPE sampler + `MedianPruner`), budget identique pour les **5 variantes principales**
(équité de comparaison, §A.1) : 15 essais, 80 epochs max par essai, patience=12, graine fixe=42.

Espace de recherche (`src/optimization/optimize.py::build_search_space`) :

| Hyperparamètre | Domaine | Condition |
|---|---|---|
| `repr_dim` | {8, 16, 32} | partagé entre tous les encodeurs actifs de la variante |
| `lr_encoders` | log-uniforme [1e-4, 5e-2] | toujours |
| `lr_fusion` | log-uniforme [1e-4, 5e-2] | toujours |
| `weight_decay` | log-uniforme [1e-6, 1e-2] | toujours |
| `batch_size` | {16, 32, 64} | toujours |
| `modality_dropout` | [0, 0.5] | si >1 modalité |
| `county_unk_dropout` | [0, 0.5] | si "county" présent |

Le pruning intermédiaire (`trial.report`/`should_prune` à chaque epoch, branché dans
`train_one_seed` via un paramètre `optuna_trial` optionnel) permet d'arrêter tôt les essais peu
prometteurs sans gaspiller le budget — cohérent avec la pratique recommandée par l'énoncé (E.3
mentionne explicitement la nécessité de ne pas "tout faire tourner jusqu'au bout" sans discernement).

### 3.2 Résultats par variante

| Variante | val_rmse (meilleur essai) | Essais élagués (pruning) | Hyperparamètres clés retenus |
|---|---|---|---|
| unimodal_weather | 16,775 | 5/15 | repr_dim=32, lr_encoders=0,0014, batch_size=16 |
| unimodal_ndvi | 19,559 | 3/15 | repr_dim=32, lr_encoders=0,0039, batch_size=16 |
| unimodal_county | 18,637 | 2/15 | repr_dim=32, county_unk_dropout=0,054 |
| fusion_simple | 16,480 | 4/15 | repr_dim=16, modality_dropout=0,123, county_unk_dropout=0,319 |
| **fusion_retenue** | 16,713 | 6/15 | repr_dim=32, batch_size=64, modality_dropout=0,085, county_unk_dropout=0,033 |

Le pruning (`MedianPruner`) a effectivement arrêté 2 à 6 essais sur 15 selon la variante, sans
jamais annuler l'intégralité du budget — comportement attendu.

**Validation par ré-entraînement complet (5 graines, budget final)** : la meilleure configuration
Optuna pour `fusion_retenue` a été ré-entraînée avec le protocole complet de la Partie A (5
graines, budget 300/30) pour obtenir un vrai RMSE de test comparable au tableau principal :

| Variante | RMSE test (défaut, 5 graines) | RMSE test (optimisé Optuna, 5 graines) |
|---|---|---|
| fusion_retenue | 16,358 ± 0,360 | **14,934 ± 0,673** |

**Résultat marquant** : l'optimisation à elle seule **ferme la quasi-totalité de l'écart** entre
la fusion et la météo seule observé en Tâche 4 (écart initial +2,00 RMSE -> écart résiduel +0,57
RMSE face à `unimodal_weather` par défaut, 14,362 ± 0,100). Ceci change la lecture du résultat
négatif de la Tâche 4 : une partie de l'écart initial était due à des hyperparamètres par défaut
sous-optimaux pour la fusion, pas uniquement à une limite architecturale.

### 3.3 Importance des hyperparamètres

Pour `fusion_retenue`, l'importance des hyperparamètres (fANOVA, `optuna.importance.get_param_importances`,
sans dépendance à `scikit-learn`) :

| Hyperparamètre | Importance |
|---|---|
| lr_encoders | 0,239 |
| modality_dropout | 0,222 |
| county_unk_dropout | 0,195 |
| weight_decay | 0,182 |
| lr_fusion | 0,149 |
| repr_dim | 0,008 |
| batch_size | 0,004 |

Les taux de dropout (modality + county UNK) sont, avec le taux d'apprentissage des encodeurs,
les hyperparamètres les plus déterminants pour `fusion_retenue` — cohérent avec l'ablation de la
Partie C, qui montre que le *county UNK dropout* est le composant le plus critique de toute
l'architecture. À l'inverse, `repr_dim` et `batch_size` ont une influence marginale.

<div style="page-break-after: always;"></div>

## 4. Partie C — Études d'ablation

Résultats moyens sur 5 graines (RMSE test, bu/acre), écart vs `fusion_retenue` :

| Configuration | RMSE (moy. ± é.-t.) | Écart vs modèle complet |
|---|---|---|
| **Modèle complet (fusion_retenue)** | 16,36 ± 0,36 | — |
| Sans comté (-> météo seule) | 14,36 ± 0,10 | **-2,00** |
| Sans météo (-> NDVI seule) | 25,34 ± 0,59 | +8,98 |
| Sans NDVI (-> comté seul) | 20,49 ± 0,00 | +4,13 |
| Fusion retenue -> concaténation (fusion_simple) | 16,04 ± 1,10 | -0,32 |
| Fusion retenue -> fusion tardive | 17,76 ± 1,01 | +1,40 |
| Sans *modality dropout* | 16,72 ± 0,91 | +0,36 |
| **Sans *county UNK dropout*** | **54,91 ± 21,04** | **+38,55** |
| Sans pertes auxiliaires | non applicable (aucune utilisée, lambda=0 par défaut) | — |
| Encodeurs figés vs affinés | non applicable (aucun encodeur pré-entraîné) | — |

**Résultat le plus important de cette étude** : retirer le *county UNK dropout* (le correctif
trouvé en Tâche 4 §4.4) fait exploser le RMSE à **54,9 ± 21,0** — quasiment identique à
l'instabilité catastrophique observée la première fois en Tâche 4 (65,7 ± 20,5) avant correctif.
Cette ablation **reproduit expérimentalement**, de façon contrôlée, le bug déjà diagnostiqué :
sans ce mécanisme, l'embedding "comté inconnu" (utilisé pour 100% des comtés de test, jamais vus
à l'entraînement) reste à son initialisation aléatoire, et FiLM injecte ce bruit dans les
représentations météo/NDVI. **C'est de loin le composant le plus critique de l'architecture** —
bien plus que FiLM/GMU eux-mêmes (la concaténation simple fait presque aussi bien, -0,32).

La fusion tardive (+1,40) est nettement moins bonne que FiLM+GMU, confirmant que la modulation
conditionnelle par comté apporte un vrai bénéfice par rapport à une simple moyenne pondérée par
modalité. Le *modality dropout* a un effet positif mais modeste (+0,36 sans lui) comparé au
*county UNK dropout* — cohérent avec le fait qu'il cible la robustesse (Partie D), pas la
précision brute.

<div style="page-break-after: always;"></div>

## 5. Partie D — Robustesse

### 5.1 Modalités manquantes (fusion_retenue, baseline RMSE=16,68)

| Taux manquant | Comté | Météo | NDVI |
|---|---|---|---|
| 0% | 16,68 | 16,68 | 16,68 |
| 25% | 16,68 | 18,21 | 16,77 |
| 50% | 16,68 | 19,69 | 16,49 |
| 100% | 16,68 | 22,01 | 16,42 |

Le comté est **totalement insensible au masquage** — attendu : dans `FiLMGMUFusion`, le comté est
la variable de **conditionnement** (`cond`), jamais multipliée par le masque de présence (seules
les représentations météo/NDVI le sont). Masquer le comté au sens du masque de présence ne
"retire" donc rien côté FiLM — une limite méthodologique de la convention de masquage pour cette
architecture précise, déjà visible dans l'ablation de masquage de la Tâche 4 (dégradation=+0,000).
La météo dégrade progressivement (+5,3 à 100% manquant) — nettement moins que `fusion_simple`
(+132 en Tâche 4). Le NDVI manquant **n'aggrave presque pas, et améliore même légèrement** le
RMSE à 100% — cohérent avec l'anomalie NDVI documentée en Tâche 3 (valeurs dupliquées entre
comtés) : ce signal semble apporter plus de bruit que d'information utile.

### 5.2 Bruit et valeurs aberrantes

| Intensité | Bruit météo | Bruit NDVI | | Taux aberrant | Aberrant météo | Aberrant NDVI |
|---|---|---|---|---|---|---|
| 0 | 16,68 | 16,68 | | 0% | 16,68 | 16,68 |
| 0,5 sigma / 10% | 16,39 | 16,42 | | 10% | 25,12 | 19,76 |
| 1 sigma / 25% | 21,28 | 16,86 | | 25% | 24,03 | 21,96 |
| 2 sigma / 50% | 29,82 | 17,61 | | 50% | 45,02 | 24,78 |
| 4 sigma | 38,54 | 20,35 | | | | |

Le modèle est **très sensible à un bruit modéré sur la météo** (RMSE presque doublé dès 1 sigma de
bruit gaussien, et seulement 10% de valeurs aberrantes suffisent à faire passer le RMSE de 16,7 à
25,1) — cohérent avec le fait que la météo est la modalité dominante. Le NDVI dégrade plus
lentement, renforçant l'hypothèse d'un signal déjà faible exploité prudemment par le modèle.

### 5.3 Incohérence entre modalités

| Modalité mélangée | RMSE | Dégradation | Corrélation avec prédictions cohérentes |
|---|---|---|---|
| Comté | 16,68 | +0,00 | 1,00 (aucun effet) |
| **Météo** | 23,23 | **+6,55** | **0,17** |
| NDVI | 16,10 | -0,57 | 0,84 |

Mélanger la météo entre exemples **change nettement les prédictions** (corrélation chute à 0,17
avec les prédictions normales) : le modèle **suit** activement la météo, même incohérente avec
le reste. Le NDVI mélangé change peu les prédictions (corrélation 0,84) — le modèle s'appuie peu
dessus, cohérent avec D.1/D.2. Le comté est structurellement indifférent à ce test (même raison
qu'en D.1).

### 5.4 Décalage de distribution (entraînement 2019 -> validation 2020 -> test 2021)

Avec seulement 3 années réelles disponibles (2019-2021), le seul test de décalage de distribution
praticable est temporel : entraînement sur 2019 (88 lignes), validation sur 2020 (95 lignes),
test sur 2021 (84 lignes) — à lire comme une démonstration de méthode, pas un résultat définitif
(volumes nettement plus petits et plus bruités qu'un vrai test inter-pays/inter-source).

**Bug réel découvert et corrigé pendant ce calcul** : la première exécution donnait des RMSE
aberrants (de l'ordre de 10^8). Cause racine : la météo NASA POWER est un point unique par État et
par année (limite déjà documentée, `docs/MODEL_CARD.md`) — au sein d'une seule année
d'entraînement, son écart-type inter-comtés est quasi nul (~1,8e-15, du bruit flottant, pas une
vraie variance nulle). La normalisation standard `(x - mean) / (std + 1e-8)` divise alors par un
nombre proche de zéro, et toute vraie différence météo réelle entre 2019 et 2021 (une autre
année, donc une autre valeur) explose numériquement. Corrigé en plafonnant l'écart-type par
l'écart-type inter-années calculé sur l'ensemble des données (reflète l'échelle physique réelle
de la variable plutôt qu'un epsilon numérique arbitraire) — voir `src/robustness_distribution_shift.py::compute_normalization_stats`.
Ce bug est lui-même un résultat de robustesse en soi : **une feature à variance quasi nulle au
sein d'une seule année d'entraînement est intrinsèquement fragile à tout décalage temporel**,
indépendamment du modèle utilisé.

| Modèle | RMSE test (2021), moy. ± é.-t. (3 graines) | RMSE split par entité (Tâche 3/4) |
|---|---|---|
| unimodal_weather | 26,30 ± 1,68 | 14,36 ± 0,10 |
| **fusion_retenue** | **20,79 ± 2,73** | 16,36 ± 0,36 |

Recouvrement comté train(2019)/test(2021) : **92,9%** — à l'inverse du split par entité (Tâche 3),
où ce recouvrement est toujours 0% par construction. L'embedding de comté peut donc être
réellement exploité ici (ce ne sont pas tous des "comtés inconnus").

**Résultat marquant : le classement s'inverse sous décalage temporel.** Sur le split principal
(par entité), la météo seule bat la fusion (14,36 vs 16,36). Sous décalage temporel, c'est
l'inverse : `fusion_retenue` dégrade moins (+4,43 RMSE vs son score sur le split principal) que
`unimodal_weather` (+11,94). Interprétation cohérente avec le §5.1-5.3 : la météo, réduite à une
quasi-constante par année, porte une information **extrêmement fragile** d'une année sur l'autre,
alors que la fusion peut s'appuyer en complément sur le comté (recouvrement 92,9% ici, donc
réellement appris) et le NDVI (variation réelle intra-année entre comtés). **Ce résultat renforce
la décision de choisir `fusion_retenue` comme modèle final (Partie F)** : plus robuste non
seulement aux modalités manquantes/bruitées (D.1-D.3) mais aussi à un contexte temporel non vu.

<div style="page-break-after: always;"></div>

## 6. Partie E — Explicabilité

Nos 3 modalités sont toutes tabulaires (comté catégoriel, météo et NDVI continus) — pas
d'image/texte/audio dans ce projet. Grad-CAM/Integrated Gradients (pensés pour des pixels/tokens)
ne s'appliquent donc pas directement ; nous utilisons à la place des **valeurs de Shapley exactes
au niveau modalité** (8 sous-ensembles, calcul à la main, sans la librairie `shap` — décision
documentée dans `docs/inputs/tache5_enonce.md` pour éviter le conflit DLL pyarrow/PyTorch déjà
rencontré en Tâche 4) et de la **permutation importance** pour l'explicabilité intra-modalité.

### 6.1 Contribution des modalités (Shapley global, fonction caractéristique = -RMSE test)

| Modalité | Valeur de Shapley |
|---|---|
| Comté | 0,0000 |
| **Météo** | **5,2105** |
| NDVI | -0,3734 |

La météo domine très largement. Le NDVI a une contribution **négative** : ajouter cette modalité
dégrade légèrement la RMSE globale, cohérent avec l'anomalie de données NDVI (Tâche 3) et les
résultats de robustesse (§5.1-5.3). Le comté a une valeur de Shapley **exactement nulle** — ce
n'est pas une coïncidence numérique mais une **conséquence architecturale directe** : dans
`FiLMGMUFusion.forward()`, le comté sert de variable de **conditionnement** (`cond`) pour FiLM et
n'est jamais multiplié par le masque de présence comme le sont météo/NDVI (`src/models/fusion/film_gmu.py`).
Masquer "le comté" au sens de la fonction caractéristique Shapley (qui réutilise le même mécanisme
de masquage) est donc un **no-op mathématique** pour cette architecture précise — à ne pas lire
comme "le comté ne sert à rien" (voir au contraire §6.4, où la porte GMU varie bel et bien selon
le comté une fois qu'on regarde l'intérieur du mécanisme FiLM plutôt que le masquage).

![Shapley par modalité](../../reports/plots/shapley_modalities.png)

### 6.2 Interactions (résidu de type EMAP, Hessel & Lee 2020, simplifié)

Sur un échantillon de 10 exemples de test, le résidu d'interaction (prédiction complète moins
baseline moins somme des contributions marginales de chaque modalité seule) est **non nul pour
tous les exemples** : moyenne 0,984, min 0,146, max 3,358. Le modèle **exploite une vraie
interaction** entre modalités plutôt qu'une simple addition de contributions indépendantes —
cohérent avec le choix architectural FiLM (la météo/NDVI sont modulées *conditionnellement* au
comté, donc leur contribution individuelle dépend du contexte).

### 6.3 Explications intra-modalité (permutation importance)

| Modalité | Variable | Dégradation RMSE (mélange de la colonne) |
|---|---|---|
| Météo | **avg_temp_nasa** | **+6,668** |
| Météo | rainfall_mm_nasa | +2,038 |
| NDVI | ndvi_08 (août) | +0,504 |
| NDVI | ndvi_07 (juillet) | -0,963 |
| NDVI | (autres mois) | proches de 0, signe variable |

La température moyenne est, de loin, la variable individuelle la plus importante du modèle —
plus de 3x l'effet des précipitations. Côté NDVI, seul le mois d'août a un effet dégradant notable
(cohérent avec la fenêtre de remplissage du grain en Iowa) ; juillet dégrade *négativement* (le
mélanger améliore le RMSE), renforçant l'hypothèse que certaines colonnes NDVI apportent plus de
bruit que de signal utile pour ce modèle.

### 6.4 Porte GMU par comté

Calculée sur le **train** (69 comtés réels) : le split par entité (Tâche 3) fait que 100% des
comtés du **test** sont "inconnus" par construction (jamais vus à l'entraînement) — la porte GMU
par comté réel n'est donc observable que sur le train ; c'est une analyse descriptive de ce que
le modèle a appris, pas une évaluation de performance.

Valeur moyenne de la porte GMU (proportion météo vs NDVI dans la fusion) : moyenne 0,830,
min 0,510, max 0,990 sur 69 comtés — le gate penche donc fortement vers la météo pour la quasi-
totalité des comtés, mais avec une variation réelle et non négligeable (écart de 0,48 entre le
comté qui s'appuie le moins et celui qui s'appuie le plus sur la météo), ce qui montre que le
conditionnement par comté a un effet mesurable sur le comportement interne du modèle — même s'il
n'apparaît pas dans le Shapley au sens masquage (§6.1).

![Porte GMU par comté](../../reports/plots/gmu_gate_by_county.png)

### 6.5 Évaluation des explications (fidélité + sanity check)

**Test de fidélité** (E.3) : retirer les modalités dans l'ordre d'importance Shapley (météo puis
NDVI puis comté) donne la courbe de RMSE [22,01 ; 21,51 ; 21,51], aire sous la courbe = 43,27 ;
la moyenne sur les 6 ordres aléatoires possibles donne [18,37 ; 19,98 ; 21,51], aire = 39,92.
**L'ordre par importance dégrade la RMSE plus vite** (aire plus grande) que l'ordre aléatoire
moyen -> l'explication Shapley est fidèle au comportement réel du modèle.

**Sanity check par randomisation des poids** (Adebayo et al. 2018) : un modèle aux poids
aléatoires (non entraîné) donne des Shapley quasi nuls (`{county: 0.0, weather: 0.0074, ndvi: 0.0}`),
très différents du modèle entraîné (`{county: 0.0, weather: 5.2105, ndvi: -0.3734}`), écart
maximal = 5,20. **Verdict : PASS** — l'explication reflète bien un comportement appris, pas un
artefact de l'architecture ou du calcul.

### 6.6 Galerie d'exemples

Sur les 5 meilleures et 5 pires prédictions du test, un contraste net apparaît dans les
contributions Shapley par exemple : les **bonnes** prédictions ont des contributions
météo/NDVI de même signe qui se renforcent (ex. exemple 20 : météo +5,92, NDVI +8,45, erreur
finale -1,1 bu/acre) ; les **mauvaises** prédictions ont souvent une contribution météo qui
pousse dans le mauvais sens d'ampleur importante (ex. exemple 10 : vrai=150,6, prédit=175,2,
contribution météo -8,19 — le modèle "essaie" de corriger à la baisse mais reste à +24,6 d'erreur),
cohérent avec l'analyse d'erreurs du §2.4 (comtés rares/extrêmes mal couverts par une météo à un
seul point pour tout l'État).

<div style="page-break-after: always;"></div>

## 7. Partie F — Sélection du modèle final

| Candidat | RMSE test (5 graines) | Latence p50/p95 (CPU) | Taille | Paramètres |
|---|---|---|---|---|
| unimodal_weather | 14,362 ± 0,100 | 0,286 / 0,479 ms | 5,7 Ko | 609 |
| fusion_simple | 16,042 ± 1,095 | 0,445 / 0,833 ms | 10,7 Ko | 1 681 |
| fusion_retenue (défaut) | 16,358 ± 0,360 | 0,711 / 2,172 ms | 18,5 Ko | 3 313 |
| **fusion_retenue_optimized** | **14,934 ± 0,673** | 0,688 / 1,062 ms | 58,7 Ko | 13 601 |

**Modèle final retenu : `fusion_retenue_optimized`.**

Justification, trois arguments convergents :
1. **Performance** : l'optimisation Optuna (§3) ferme la quasi-totalité de l'écart de RMSE brut
   face à la météo seule (16,36 -> 14,93, contre 14,36 pour la météo) — ce n'est plus un compromis
   net précision/robustesse.
2. **Robustesse aux modalités manquantes/bruitées** (§5.1-5.3) : la météo seule n'a aucun
   mécanisme de repli si sa seule entrée (déjà fragile — un point par État) est manquante ou
   bruitée, alors que la fusion dégrade à peine, voire s'améliore légèrement, si le NDVI manque.
3. **Robustesse au décalage temporel** (§5.4) : sous décalage temporel, la fusion bat nettement
   la météo seule (20,79 vs 26,30 RMSE) — l'inverse du split principal.

Tous les candidats sont sub-milliseconde sur CPU et de quelques dizaines de Ko — la latence et la
taille ne sont pas un facteur discriminant ici (contrairement à un déploiement mobile/edge, hors
périmètre).

**Limite assumée** : les tests de robustesse (Partie D) et d'explicabilité (Partie E) ont été
conduits sur la configuration **par défaut** de `fusion_retenue`, avant l'optimisation Optuna.
L'architecture est identique (seuls les hyperparamètres changent) et l'ablation de masquage du
comté confirme une dégradation nulle (0,0) également sur la configuration optimisée — mais les
autres résultats qualitatifs de robustesse/explicabilité n'ont pas été re-vérifiés numériquement
sur `fusion_retenue_optimized` (piste d'amélioration pour une itération future).

Le modèle final est enregistré dans le **registre de modèles MLflow** sous le nom
`fusion_retenue_optimized`, avec l'alias `production` pointant vers sa version la plus récente —
prêt à être chargé par l'API de la Tâche 6 sans copie manuelle de fichier.

Model card complète : `docs/MODEL_CARD.md` (annexe).

<div style="page-break-after: always;"></div>

## 8. Bonus / au-delà du minimum demandé

- **5 graines au lieu de 3** (recommandation explicite de l'énoncé, Partie A.1) pour les 5
  variantes principales, re-entraînement complet via `dvc repro`.
- **Reproduction contrôlée d'un bug déjà corrigé** : l'ablation "sans *county UNK dropout*"
  (§4) reproduit expérimentalement l'instabilité catastrophique du token "comté inconnu" déjà
  diagnostiquée en Tâche 4, cette fois comme un résultat d'ablation argumenté plutôt qu'un
  incident fortuit.
- **Découverte et correction en direct d'un second bug réel**, cette fois pendant le calcul du
  test de décalage temporel (§5.4) : explosion numérique due à un écart-type quasi nul pour une
  feature météo constante au sein d'une année. Corrigé avec une justification physique (plancher
  d'écart-type inter-années) plutôt qu'un epsilon numérique arbitraire, et le bug lui-même est
  documenté comme un résultat de robustesse en soi.
- **Résidu d'interaction de type EMAP** (Hessel & Lee 2020, simplifié) en complément du Shapley
  marginal, pour vérifier que le modèle exploite de vraies interactions entre modalités (§6.2).
- **Sanity check par randomisation des poids** (Adebayo et al. 2018) et **test de fidélité**
  (comparaison ordre d'importance vs moyenne sur tous les ordres aléatoires) pour valider que les
  explications Shapley reflètent un comportement réellement appris (§6.5).
- **Porte GMU recalculée sur le train** après avoir détecté que le calcul naïf sur le test ne
  donnait qu'un seul comté ("inconnu", conséquence du split par entité) — diagnostic honnête
  d'une limite méthodologique plutôt qu'un chiffre présenté sans explication (§6.4).
- **Enregistrement MLflow Model Registry** avec alias `production` (Partie F), préparant
  directement le déploiement de la Tâche 6.
- Toutes les nouvelles librairies (`optuna`) vérifiées manuellement sans conflit avec PyTorch sur
  Windows avant usage, en suivant la procédure de précaution établie en Tâche 4 ; `shap` a été
  délibérément évité pour la même raison.

## 9. Limites et pistes pour la Tâche 6

**Limites assumées de cette évaluation** (détaillées aussi dans `docs/MODEL_CARD.md`) :

- Jeu de données petit (267 lignes, 3 années, ~90 comtés) : les IC bootstrap sont larges et les
  tests de Wilcoxon (n=5 graines) ne peuvent structurellement jamais atteindre la significativité
  à 5% — l'évidence repose sur la cohérence entre plusieurs méthodes (IC, ablation, robustesse),
  pas sur un seul test statistique.
- Le test de décalage de distribution (§5.4) est un substitut pragmatique (décalage temporel sur
  3 ans) à un vrai test inter-pays/inter-source, faute de données suffisantes pour un découpage
  plus riche.
- La météo à un seul point par État reste le principal facteur de fragilité du système (§5.2,
  §5.4) — une amélioration de données (grille météo par comté) serait plus impactante que tout
  réglage de modèle.
- L'architecture FiLM+GMU rend le comté insensible au masquage de modalité par construction
  (§5.1, §6.1) : toute évaluation de robustesse/explicabilité impliquant le "masquage du comté"
  doit être lue avec cette réserve.

**Pistes pour la Tâche 6 (déploiement, monitoring)** :

- Servir `fusion_retenue_optimized` via une API (ex. FastAPI) à partir du modèle déjà enregistré
  dans le registre MLflow (alias `production`, §7).
- Monitoring en production : suivre la distribution des features d'entrée (en particulier la
  météo, feature la plus fragile) pour détecter un décalage de distribution similaire à celui
  simulé en §5.4, avant qu'il ne dégrade silencieusement les prédictions.
- Exposer une estimation d'incertitude par prédiction (ex. IC bootstrap par exemple, pas
  seulement agrégé) pour que l'utilisateur final sache quand faire moins confiance au modèle
  (comtés rares, météo looking aberrante).
- Réutiliser le test de robustesse au bruit/valeurs aberrantes (§5.2) comme un test de non-
  régression automatisé avant chaque déploiement d'un nouveau modèle.

## 10. Références

Mêmes références que l'énoncé officiel (`docs/inputs/tache5_enonce.md`, section 10).
