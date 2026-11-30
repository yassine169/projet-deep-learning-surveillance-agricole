# Partie B — Étude des approches de fusion de données multimodales

Projet 7 — Surveillance agricole par télédétection. Ce document couvre les trois sections
demandées : B.1 (étude bibliographique), B.2 (choix argumenté sur nos données), B.3
(architecture et algorithmes proposés).

> **⚠️ Mise à jour (2026-11-29) — changement de jeu de données.** Les sous-sections B.2.1 à
> B.2.4 ci-dessous ont été écrites pour l'ANCIEN jeu de données (Kaggle multi-pays 2008-2013,
> 9 cultures, NDVI simulé) et sont conservées à titre de **méthode**. Le projet utilise
> désormais le rendement du maïs par comté de l'Iowa (USDA NASS, 2019-2021) avec un vrai NDVI
> mensuel (Earth Engine/Sentinel-2) — voir `docs/DATA_CARD.md`. Il n'y a plus qu'**une seule
> culture** (maïs), donc l'argument central de l'ancienne analyse (`crop` explique 85,7 % de
> la variance) ne s'applique plus. **La section B.2.5 contient l'analyse refaite sur les
> vraies données réellement collectées** (USDA NASS + Earth Engine, exécution complète
> validée) : le comté (`fips`) explique mesurément 45,1 % de la variance du rendement,
> confirmant empiriquement le choix de conditionner FiLM sur le comté plutôt que sur la
> culture (architecture mise à jour en B.3).

## B.1 — Étude bibliographique

### B.1.1 Les trois niveaux classiques de fusion

**Fusion précoce** (*early fusion*, niveau données/caractéristiques) — Les représentations de
chaque modalité sont combinées (le plus souvent par concaténation) **avant** l'apprentissage
du modèle principal. Le modèle ne voit ensuite plus qu'un seul vecteur d'entrée. Simple à
mettre en œuvre, mais suppose que toutes les modalités sont déjà alignées et de granularité
comparable [1].

**Fusion tardive** (*late fusion*, niveau décision) — Un modèle indépendant est entraîné par
modalité, puis leurs prédictions sont combinées : vote majoritaire, moyenne (pondérée ou non),
ou un petit modèle "stacking" appris par-dessus les prédictions [1]. Chaque modalité peut
utiliser l'architecture la plus adaptée à sa nature (CNN pour l'image, dense pour le
tabulaire...), mais les interactions fines entre modalités (ex. *comment* la météo modifie
l'effet du NDVI) sont perdues : seules les décisions finales sont combinées.

**Fusion intermédiaire / hybride** (niveau représentations apprises) — Chaque modalité passe
par son propre encodeur, produisant un vecteur de caractéristiques ("représentation
latente") ; c'est seulement **ces vecteurs** qui sont combinés, au sein du réseau, avant la
tête de prédiction. L'ensemble s'entraîne de bout en bout. C'est l'approche qui permet le
mieux de capter des interactions non linéaires entre modalités, au prix d'un peu plus de
complexité de conception [1].

### B.1.2 Mécanismes de fusion

| Mécanisme | Principe |
|---|---|
| Concaténation | Empile les vecteurs de chaque modalité ; le réseau apprend ensuite à pondérer chaque dimension. Simple, mais traite toutes les modalités de façon statique (le même poids, pour tout exemple). |
| Somme / produit pondérés | Combine les représentations (déjà projetées dans un espace commun) par une somme ou un produit élément par élément, avec des poids appris ou fixes. |
| GMU — *Gated Multimodal Unit* [4] | Apprend, **par exemple**, un portail (sigmoïde, entre 0 et 1) qui décide combien chaque modalité doit peser dans la combinaison. Utile quand une modalité est parfois peu fiable ou peu informative pour un exemple donné. |
| FiLM — *Feature-wise Linear Modulation* [5] | Une modalité (ou une variable de conditionnement) apprend deux vecteurs `(γ, β)` qui modulent (échelle + décalage) les caractéristiques d'une autre modalité : `FiLM(h) = γ ⊙ h + β`. Capture une interaction **conditionnelle** entre modalités, pas juste une pondération statique. |
| TFN — *Tensor Fusion Network* [2] | Calcule le produit tensoriel (extérieur) des représentations de chaque modalité, capturant explicitement toutes les interactions d'ordre 2 et 3 entre modalités. Puissant mais la taille du tenseur croît exponentiellement avec le nombre de modalités. |
| LMF — *Low-rank Multimodal Fusion* [3] | Approxime le même produit tensoriel que TFN par une décomposition de rang faible, réduisant drastiquement le nombre de paramètres tout en gardant l'essentiel des interactions d'ordre supérieur. |
| MCB / MFB (pooling bilinéaire) | Approche historiquement utilisée en VQA (*Visual Question Answering*) : combine deux représentations par un produit extérieur compressé (via *hachage de comptage* pour MCB, factorisation pour MFB), moins coûteux qu'un produit tensoriel complet. |
| Attention croisée / transformers multimodaux [6] | Une modalité "interroge" (query) une autre (key/value) pour savoir quelles parties regarder — ex. quelle portion de séquence météo est pertinente pour une image donnée. Très expressif, mais demande davantage de données et de calcul pour s'entraîner correctement. |
| Goulots d'attention (*attention bottlenecks*) [7] | Force l'échange d'information entre modalités à passer par un petit nombre de jetons latents partagés plutôt qu'une attention croisée complète — réduit le coût de calcul tout en gardant l'essentiel du bénéfice de l'attention. |
| Alignement contrastif (type CLIP) [8] | N'apprend pas à "fusionner" au sens classique, mais à rapprocher dans un espace commun les représentations de paires correspondantes (image ↔ texte) via une perte contrastive — utile surtout pour la recherche/l'alignement cross-modal, moins pour une tâche de régression directe comme ici. |
| Fusion par graphes | Modélise chaque modalité (ou chaque capteur/nœud) comme un nœud d'un graphe, et apprend les interactions via des couches de convolution de graphe — pertinent quand la structure relationnelle entre entités (ex. stations météo voisines) est elle-même informative. |

### B.1.3 Difficultés propres au multimodal

- **Hétérogénéité des représentations** : image (grille de pixels), série temporelle, tableau
  structuré — des natures de données incompatibles sans encodage préalable.
- **Alignement** (temporel ou sémantique) : les modalités ne sont pas toujours mesurées aux
  mêmes instants ni à la même granularité spatiale.
- **Modalités manquantes à l'inférence** : un capteur en panne, une image indisponible
  (couverture nuageuse) — le modèle doit rester utilisable même sans toutes les modalités.
- **Déséquilibre entre modalités** : une modalité à très forte dimensionnalité (image) peut
  dominer l'apprentissage au détriment d'une modalité plus modeste mais tout aussi pertinente.
- **Coût de calcul** : les mécanismes les plus expressifs (TFN, attention croisée complète)
  deviennent rapidement coûteux quand le nombre de modalités ou leur dimension augmente.
- **Interprétabilité** : plus le mécanisme de fusion est complexe, plus il devient difficile
  d'expliquer la contribution de chaque modalité à une prédiction donnée.

### B.1.4 Tableau comparatif

| Approche | Principe | Avantages | Limites | Conditions d'usage / réf. |
|---|---|---|---|---|
| Fusion précoce | Concatène les données/caractéristiques brutes avant le modèle | Simple, peu de paramètres supplémentaires | Suppose un alignement et une granularité déjà comparables ; ne capture pas d'interaction riche | Modalités déjà homogènes, peu de redondance/conflit entre elles [1] |
| Fusion tardive | Un modèle par modalité, combinaison des décisions | Modularité (chaque modalité garde l'architecture adaptée) ; robuste si une modalité manque (on ignore juste sa prédiction) | Perd les interactions fines entre modalités ; les erreurs ne se corrigent pas mutuellement avant la décision | Modalités très différentes en maturité/disponibilité, ou contrainte à entraîner séparément [1] |
| Intermédiaire — concaténation | Encodeurs séparés, puis concaténation des représentations | Simple à implémenter, bon compromis par défaut, interactions de 1er ordre apprises par les couches denses suivantes | Pas d'interaction *conditionnelle* explicite (une modalité ne peut pas moduler directement une autre) | Peu de modalités (2-4), volume de données modeste, bonne baseline avant d'essayer plus complexe |
| Intermédiaire — GMU/FiLM | Porte apprise (GMU) ou modulation conditionnelle (FiLM) entre représentations | Pondère/conditionne dynamiquement selon l'exemple ; robuste aux modalités peu informatives ; reste interprétable (on peut lire la porte/les paramètres de modulation) | Un peu plus de paramètres et de conception que la concaténation simple | Quand une modalité est parfois bruitée/peu fiable, ou quand une variable catégorielle module fortement l'effet d'une variable continue [4][5] |
| Intermédiaire — TFN/LMF | Produit tensoriel (complet ou factorisé) des représentations | Capture explicitement les interactions d'ordre 2/3 entre modalités | TFN : explosion combinatoire du nombre de paramètres ; LMF atténue ce coût mais reste plus complexe à régler | Peu de modalités, volume de données suffisant pour estimer ces interactions sans sur-apprentissage [2][3] |
| Intermédiaire — attention croisée / transformers | Chaque modalité interroge les autres via un mécanisme d'attention | Très expressif, état de l'art sur de nombreuses tâches vision+texte/séquence | Demande beaucoup de données et de calcul pour s'entraîner correctement ; risque de sur-apprentissage sur petit volume | Modalités riches en séquence/image, volumes de données importants (milliers à millions d'exemples) [6][7] |
| Alignement contrastif (CLIP) | Rapproche les représentations de paires correspondantes dans un espace commun | Excellent pour la recherche/l'alignement cross-modal, apprentissage auto-supervisé possible | Pas directement conçu pour une tâche de régression supervisée comme la nôtre | Recherche d'image par texte, zero-shot, pré-entraînement à grande échelle [8] |

## B.2 — Choix argumenté, basé sur les caractéristiques mesurées de NOS données

> **Les sous-sections B.2.1 à B.2.4 ci-dessous portent sur l'ANCIEN jeu de données** (Kaggle
> multi-pays, 9 cultures, NDVI simulé) et sont conservées comme exemple de méthode. Voir la
> section **B.2.5** pour la discussion qualitative appliquée au nouveau jeu de données
> (Iowa/USDA NASS/Earth Engine), sans chiffres mesurés puisque la collecte réelle n'a pas pu
> être exécutée dans cet environnement (voir `docs/DATA_CARD.md`, §3).

### B.2.1 Caractéristiques mesurées (ANCIEN dataset Kaggle, `data/interim/merged.csv`, 1 427 lignes)

| Caractéristique | Valeur mesurée |
|---|---|
| Nombre de lignes | 1 427 (943 train / 242 val / 242 test) |
| Pays | 4 (Brazil, France, India, Tunisia) |
| Années | 6 (2008-2013) |
| Cultures (`crop`) | 9 |
| Dimension modalité météo | 5 variables continues (rainfall_kaggle, rainfall_nasa, avg_temp_kaggle, avg_temp_nasa, pesticides_tonnes) |
| Dimension modalité végétation | 1 variable continue (`ndvi_mean`, **simulée par défaut**, voir `docs/DATA_CARD.md`) |
| Valeurs manquantes | 0% sur toutes les colonnes (après nettoyage, Partie A) |
| Modalités manquantes par ligne | Aucune (toutes les lignes du dataset final ont les 3 modalités, par construction de la jointure) |

### B.2.2 Le signal est presque entièrement porté par `crop`, pas par les variables continues

Décomposition de variance du rendement (`yield_hg_ha`), par ANOVA à un facteur (η² = part de
variance totale expliquée par le groupe) :

| Variable groupante | η² (part de variance expliquée) |
|---|---|
| `crop` (culture) | **85.7 %** |
| `crop` × `country` (combinés) | **99.5 %** |
| `country` (pays) seul | 0.5 % |
| `year` (année) seul | 0.1 % |

Et la corrélation linéaire **marginale** (sans conditionner sur la culture) entre chaque
variable continue et le rendement est quasi nulle : |r| < 0.04 pour `rainfall_mm_kaggle`,
`pesticides_tonnes`, `avg_temp_kaggle`, `avg_temp_nasa`, `rainfall_mm_nasa` et `ndvi_mean`.

**Mais ce n'est pas que la météo soit inutile — c'est un paradoxe de Simpson.** En
conditionnant sur la culture (corrélation calculée **à l'intérieur** de chaque groupe
`crop`), les corrélations météo↔rendement redeviennent fortes, par exemple :

| Culture | rainfall_mm_kaggle | avg_temp_nasa |
|---|---|---|
| Cassava | r = -0.99 | r = 0.27 |
| Sweet potatoes | r = 0.94 | r = -0.39 |
| Soybeans | r = 0.87 | r = -0.27 |
| Wheat | r = -0.26 | r = -0.78 |
| Rice, paddy | r = 0.67 | r = -0.47 |

Le **signe** et l'**intensité** de la relation pluie/température ↔ rendement changent
fortement **selon la culture** (agronomiquement logique : le riz et le soja réagissent très
différemment à la pluie que le blé ou le manioc). Le NDVI, lui, reste faiblement corrélé
**même conditionnellement** (cohérent avec le fait qu'il est actuellement simulé par bruit
aléatoire, voir `docs/DATA_CARD.md`).

**Conclusion clé pour l'architecture** : il existe une vraie **interaction conditionnelle**
entre la culture (catégorielle) et la météo (continue) — la culture doit pouvoir **moduler**
la façon dont la météo est utilisée, pas seulement être concaténée à côté. C'est exactement
ce que modélise une modulation conditionnelle de type **FiLM**, et c'est un argument
beaucoup plus spécifique et étayé qu'une simple affirmation générale sur la fusion
multimodale.

### B.2.3 Discussion des 7 critères du PDF

| Critère | Discussion sur NOS données |
|---|---|
| **Nature des modalités** | Deux modalités continues de faible dimension (météo : 5, NDVI : 1) + deux modalités catégorielles (crop : 9 valeurs, country : 4 valeurs). Pas d'image ni de séquence dans le dataset actuel (le projet visait des images Sentinel-2, mais celles-ci ne sont pas encore intégrées au pipeline, voir limites ci-dessous). Granularité identique pour toutes les modalités continues (une valeur agrégée par pays/année). |
| **Alignement** | Déjà résolu par la Partie A : jointure stricte sur (`country`, `year`), avec comptage explicite des pertes (`src/alignment/align.py`). Pas d'alignement temporel fin à gérer ici (toutes les valeurs sont déjà annuelles). |
| **Interactions inter-modales** | **Fortes et conditionnelles**, démontrées empiriquement ci-dessus (§B.2.2) : la culture module l'effet de la météo sur le rendement. Argument direct pour un mécanisme de fusion conditionnel (FiLM) plutôt qu'une simple concaténation statique. |
| **Modalités manquantes** | Aucune manquante dans le dataset actuel (jointure stricte), mais le **NDVI réel** (une fois activé, `ndvi.source: real`) pourra être absent pour certaines scènes trop nuageuses (`docs/explications.md`, étape 2) — l'architecture doit donc prévoir un masque de modalité manquante dès maintenant, même s'il n'est pas exercé sur les données actuelles. |
| **Volume de données** | **Très modeste** : 943 lignes d'entraînement. Beaucoup trop peu pour entraîner un mécanisme d'attention croisée ou un Transformer multimodal à partir de zéro (ces mécanismes ont besoin de milliers à millions d'exemples [6][7]) — un tel choix sur-apprendrait presque certainement. Des encodeurs légers (MLP à 1-2 couches, embeddings catégoriels de faible dimension) sont beaucoup plus appropriés. |
| **Ressources de calcul** | Pas de GPU garanti (projet étudiant). Les encodeurs proposés (MLP + embeddings) s'entraînent en quelques secondes sur CPU — aucune contrainte matérielle particulière. |
| **Interprétabilité** | Importante pour un projet agronomique (expliquer *pourquoi* un rendement est prédit). FiLM et GMU restent interprétables : on peut lire les paramètres `(γ, β)` appris par culture, et la valeur de la porte GMU pour juger de la contribution relative du NDVI. |

### B.2.4 Recommandation

**Fusion intermédiaire**, avec :
- Un encodeur léger par modalité continue (MLP dense, pas de LSTM : pas de série temporelle
  conservée dans le pipeline actuel, seulement des agrégats annuels).
- Des **embeddings catégoriels** pour `crop` et `country` (pas de simple one-hot concaténé :
  l'eta² ci-dessus montre que ces deux variables portent l'essentiel du signal, elles
  méritent un traitement à part entière, pas un détail parmi d'autres caractéristiques).
- Une **modulation FiLM** : `(crop, country)` → `(γ, β)` qui module la représentation
  météo/NDVI — directement motivée par l'interaction conditionnelle mesurée en §B.2.2.
- Une **porte GMU** sur la contribution du NDVI, pour que le modèle apprenne (et qu'on
  puisse vérifier) à peu peser cette modalité tant qu'elle reste simulée.
- **Modality dropout** pendant l'entraînement (masquer aléatoirement NDVI) pour préparer la
  robustesse à de vraies absences de NDVI (couverture nuageuse) une fois la collecte réelle
  généralisée.

**L'attention croisée / les transformers multimodaux sont explicitement jugés NON
justifiés en l'état** : le volume (943 lignes d'entraînement) est trop faible, et il n'y a
actuellement ni séquence temporelle ni image réelle dans le pipeline pour qu'un mécanisme
d'attention ait quelque chose de substantiel à apprendre au-delà de ce que FiLM/GMU
capturent déjà. Ce choix pourra être reconsidéré si le projet intègre de vraies images
Sentinel-2 (patches) en plus des agrégats NDVI scalaires.

### B.2.5 — Analyse empirique sur le NOUVEAU jeu de données (Iowa, données RÉELLES mesurées)

Contrairement à la première version de cette section, **la collecte réelle a été entièrement
exécutée** (USDA NASS QuickStats + Google Earth Engine/Sentinel-2, voir `docs/DATA_CARD.md`) et
les statistiques ci-dessous sont mesurées sur le dataset fusionné final réel
(`data/interim/merged.csv`, 267 lignes, 99 comtés, 3 années 2019-2021), pas sur des données
simulées.

#### Caractéristiques mesurées

| Caractéristique | Valeur mesurée |
|---|---|
| Lignes (train / val / test) | 184 / 42 / 41 (découpage par comté : 69 / 15 / 15 comtés) |
| Comtés | 99 (Iowa) |
| Années | 3 (2019, 2020, 2021) |
| Dimension météo (continue) | 2 variables (`avg_temp_nasa`, `rainfall_mm_nasa`), **communes à tous les comtés d'une même année** |
| Dimension NDVI (continue) | 7 variables mensuelles (`ndvi_04`…`ndvi_10`), **réelles** (Sentinel-2/Earth Engine) |
| Valeurs manquantes (rendement, météo) | 0% |
| Valeurs manquantes (NDVI, par mois) | 13 à 22% selon le mois (couverture nuageuse) — sous le seuil de tolérance configuré |

#### Décomposition de variance du rendement (ANOVA, η²)

| Variable groupante | η² (part de variance expliquée) |
|---|---|
| `fips` (comté) | **45,1 %** |
| `year` (année) | **30,1 %** |

**Le comté explique une part substantielle et mesurée de la variance du rendement (45,1 %)** —
confirmant, avec de vraies données cette fois, l'hypothèse de modulation par comté retenue pour
l'architecture (§B.2.4). C'est moins dominant que l'ancienne variable `crop` (85,7 %, sur
l'ancien dataset à 9 cultures), ce qui est cohérent : ici une seule culture (maïs) élimine la
plus grosse source de variance inter-modale observée précédemment, et le comté — plausiblement
via la qualité du sol et le drainage — devient le facteur catégoriel dominant restant.

**L'année explique aussi 30,1 % de la variance**, un effet non négligeable : le rendement moyen
chute nettement en 2020 (175,0 bu/acre) par rapport à 2019 (194,3) et 2021 (200,3) — cohérent
avec l'épisode réel du *derecho* (violente tempête de vent) qui a frappé l'Iowa en août 2020 et
endommagé une large part des cultures de maïs de l'État. **Point important pour l'architecture**
: les deux variables météo agrégées annuellement (température et pluie moyennes) ont une
corrélation marginale faible avec le rendement (ci-dessous), donc **elles ne capturent pas, à
elles seules, ce choc climatique de 2020** — une limite réelle de la granularité météo actuelle
(un seul point pour tout l'État, voir `docs/DATA_CARD.md`, §4).

#### Corrélations marginales avec le rendement

| Variable | r (corrélation) |
|---|---|
| `avg_temp_nasa` | +0,07 |
| `rainfall_mm_nasa` | +0,18 |
| `ndvi_04` (avril) | -0,08 |
| `ndvi_05` (mai) | -0,05 |
| `ndvi_06` (juin) | +0,06 |
| `ndvi_07` (juillet) | -0,08 |
| `ndvi_08` (août) | +0,18 |
| **`ndvi_09` (septembre)** | **+0,34** |
| `ndvi_10` (octobre) | +0,25 |

**Le NDVI de fin de saison (septembre, octobre) est nettement plus corrélé au rendement final
que le NDVI de début de saison (avril-juillet, quasi nul).** C'est agronomiquement cohérent : en
septembre-octobre, le maïs est proche de la maturité/récolte, et la vigueur de la végétation à
ce stade reflète directement le potentiel de rendement ; en avril-juillet, le NDVI capture
surtout la levée et la croissance végétative, plus bruitée et moins prédictive du rendement
final. **Argument concret pour conserver les 7 valeurs mensuelles de NDVI dans l'encodeur**
(plutôt qu'une seule moyenne saisonnière) : l'information utile n'est pas uniformément répartie
sur les mois, un encodeur dense sur le vecteur complet peut apprendre à pondérer davantage les
mois de fin de saison.

#### ⚠️ Anomalie détectée et non totalement résolue

Une partie des comtés (≈45-48% des lignes du dataset fusionné) partagent des valeurs NDVI
**strictement identiques** (jusqu'au 15ᵉ chiffre après la virgule) avec un ou plusieurs autres
comtés, la même année. Diagnostic mené : ce n'est **pas** un problème de petit échantillon de
pixels (vérifié directement sur Earth Engine : les comtés concernés ont chacun plusieurs
centaines de milliers de pixels de maïs distincts). La cause exacte n'a pas pu être élucidée
dans le temps imparti (hypothèses non confirmées : artefact de `reduceRegions` sur des
géométries de comtés adjacents, ou dégénérescence du composite médian Sentinel-2 en cas de
couverture nuageuse totale sur une large zone un mois donné). **Ce point est documenté
explicitement plutôt que caché** : un test de qualité dédié (`tests/test_quality.py::
test_no_excessive_identical_ndvi_across_counties`) détecte toute aggravation future de cette
anomalie, et elle devra être investiguée plus avant avant d'utiliser ces données pour un
entraînement réel en Tâche 4.

#### Mise à jour de la recommandation

Les mesures confirment le choix d'une **fusion intermédiaire avec modulation FiLM conditionnée
par le comté** (η²=45,1 %, hypothèse validée) et une **porte GMU** sur la contribution
météo/NDVI (justifiée par la faible corrélation marginale de la météo actuelle, qui ne capture
pas le choc de 2020 — la porte peut apprendre à moins pondérer une modalité peu informative pour
une année donnée). Le volume reste modeste (184 lignes train, 69 comtés) : l'attention
croisée/les transformers restent non justifiés.

## B.3 — Architecture et algorithmes proposés

> **Mise à jour pour le nouveau jeu de données** : la variable de conditionnement FiLM est
> désormais le **comté** (`fips`) au lieu de `(crop, country)`, et le NDVI est un vecteur de
> plusieurs valeurs mensuelles au lieu d'un scalaire unique. L'implémentation à jour est dans
> `src/fusion/fusion_module.py` (classe `FusionModule`) ; voir `tests/test_fusion_module.py`
> pour la vérification de bout en bout sur un batch réel du pipeline.

### B.3.1 Schéma d'architecture

![Architecture de fusion](figures/architecture_fusion.png)

> Le schéma ci-dessus illustre encore l'ancienne variante (crop/country) ; voir
> `scripts/build_architecture_diagram.py` à régénérer avec les nouvelles entrées si une
> figure à jour est nécessaire pour le rapport.

| Entrée | Encodeur | Dimension de sortie | Pré-entraîné ? |
|---|---|---|---|
| `fips` (comté, jusqu'à ~99 valeurs en Iowa) | `nn.Embedding(n_counties, 8)` | 8 | Non (appris de zéro) |
| Météo (2 continues : `avg_temp_nasa`, `rainfall_mm_nasa`, normalisées train-only) | MLP dense `2 → 16 → 16` (ReLU) | 16 | Non |
| NDVI (jusqu'à 7 continues : `ndvi_04`…`ndvi_10`, une par mois avril-octobre) | MLP dense `7 → 16` (ReLU) | 16 | Non |

### B.3.2 Description formelle du module de fusion

Notations : `e_fips ∈ R^8` (embedding de comté), `h_meteo ∈ R^16`, `h_ndvi ∈ R^16`.
`m_meteo, m_ndvi ∈ {0,1}` : masques de présence de modalité (1 = présente).

**Conditionnement catégoriel (comté) :**
```
c = e_fips                                    # c ∈ R^8
```

**FiLM (le comté module la météo ET le NDVI) :**
```
(γ_m, β_m) = MLP_FiLM_meteo(c)                 # γ_m, β_m ∈ R^16
h_meteo'   = γ_m ⊙ h_meteo + β_m
(γ_n, β_n) = MLP_FiLM_ndvi(c)                  # γ_n, β_n ∈ R^16
h_ndvi'    = γ_n ⊙ h_ndvi + β_n
```

**Porte GMU sur le vecteur fusionné continu (apprend à pondérer météo vs NDVI) :**
```
u          = [h_meteo' ; h_ndvi']              # u ∈ R^32
g          = σ(W_g · u + b_g)                  # g ∈ R^32, porte element-wise
z_continu  = g ⊙ u
```

**Masquage des modalités manquantes (mis à 0 si absente, le masque informe la porte) :**
```
h_meteo' ← h_meteo' · m_meteo     (et de même pour h_ndvi' · m_ndvi, avant le calcul de g)
```

**Vecteur fusionné final et tête de prédiction :**
```
z   = [c ; z_continu]                          # z ∈ R^40
ŷ   = MLP_tete(z)                              # ŷ ∈ R (rendement predit, bu/acre)
```

### B.3.3 Pseudo-algorithme (passe avant + entraînement)

```
Entrees : batch {fips, x_meteo, x_ndvi, m_meteo, m_ndvi}, y (rendement reel, bu/acre)
Parametres : Emb_fips, Enc_meteo, Enc_ndvi, FiLM_meteo, FiLM_ndvi, W_g/b_g, Tete

1.  e_fips    <- Emb_fips(fips)                        # (batch, 8)
2.  c         <- e_fips                                # (batch, 8)
3.  h_meteo   <- Enc_meteo(x_meteo) * m_meteo          # (batch, 16) ; masque modalite absente
4.  h_ndvi    <- Enc_ndvi(x_ndvi) * m_ndvi             # (batch, 16)
5.  (gamma_m, beta_m) <- FiLM_meteo(c)
6.  h_meteo'  <- gamma_m * h_meteo + beta_m
7.  (gamma_n, beta_n) <- FiLM_ndvi(c)
8.  h_ndvi'   <- gamma_n * h_ndvi + beta_n
9.  u         <- concat(h_meteo', h_ndvi')             # (batch, 32)
10. g         <- sigmoid(W_g . u + b_g)                # porte GMU
11. z_continu <- g * u
12. z         <- concat(c, z_continu)                  # (batch, 40)
13. y_hat     <- Tete(z)                               # (batch, 1)
14. L         <- MSE(y_hat, y) + lambda * L_aux        # L_aux optionnelle (voir B.3.4)
15. retropropagation, mise a jour de tous les parametres (Adam)
```

Implémentation : `src/fusion/fusion_module.py` (`FusionModule`, `build_batch_from_dataframe`).

### B.3.4 Fonction de perte

**Perte principale** : erreur quadratique moyenne sur le rendement (régression) :
`L_tache = MSE(ŷ, y)`.

**Perte auxiliaire optionnelle** (`L_aux`, pondérée par `λ`, activable si le sur-apprentissage
est observé vu le faible volume) : une perte de reconstruction légère sur `h_meteo` (forcer
l'encodeur à garder une information suffisante pour reconstruire les variables météo
d'origine), utile comme régularisation quand peu de données sont disponibles.
`L = L_tache + λ · L_aux`, avec `λ` petit (ex. 0.1), désactivé par défaut (`λ=0`).

### B.3.5 Traitement des modalités manquantes et du déséquilibre

- **Modalité manquante** : masque explicite `m_meteo`/`m_ndvi` (déjà dans le pseudo-algorithme)
  — si une modalité est absente, son vecteur encodé est mis à zéro avant la porte GMU, qui
  peut alors apprendre à reporter tout le poids sur l'autre modalité continue. Pertinent en
  particulier pour le NDVI réel, qui peut manquer un mois donné pour un comté trop nuageux
  (voir `docs/DATA_CARD.md`, §4) — contrairement à l'ancien NDVI simulé qui ne manquait jamais.
- **Modality dropout à l'entraînement** : sur chaque exemple d'entraînement, masquer
  aléatoirement le NDVI avec une probabilité `p_dropout` (ex. 0.3), même quand il est présent,
  pour habituer le réseau à fonctionner sans lui.
- **Déséquilibre entre modalités** : la porte GMU (§B.3.2) sert justement cet objectif —
  plutôt que de fixer un poids fixe entre météo et NDVI, le réseau apprend la pondération
  adaptée ; à vérifier après entraînement sur les vraies données (test d'ablation, §B.3.7).

### B.3.6 Baselines de comparaison

| Baseline | Description |
|---|---|
| Unimodal — comté seul | `Tete(e_fips)`, sans aucune variable continue — mesure combien de signal est capté par la seule identité du comté (ex. effet sol/qualité des terres), sans météo ni NDVI. |
| Unimodal — météo seule | MLP sur les 2 variables météo seules (sans comté) — mesure le signal météo brut, sans conditionnement. **Limite connue** : la météo étant identique pour tous les comtés d'une même année dans cette version (voir `docs/DATA_CARD.md`, §4), ce baseline ne peut capter qu'un effet inter-annuel, pas inter-comté. |
| Unimodal — NDVI seul | MLP sur les variables `ndvi_04`…`ndvi_10` seules — mesure le signal de croissance végétative brut. |
| Fusion simple (concaténation) | `Tete(concat(e_fips, h_meteo, h_ndvi))`, sans FiLM ni GMU — mesure l'apport réel de la modulation conditionnelle par rapport à une simple concaténation. |
| Fusion tardive | Un modèle par modalité (ridge/MLP), moyenne pondérée des prédictions. |
| Ridge / Random Forest sur toutes les variables (one-hot comté + continues) | Baseline non neuronale classique, pour vérifier qu'un réseau de fusion apporte un gain réel par rapport à un modèle simple. |

### B.3.7 Protocole d'évaluation

- **Métriques** : RMSE et R² sur le rendement (régression, en bu/acre).
- **Découpage** : par **comté** (`src/preprocessing/split.py`, stratégie `by_entity`), jamais
  par année vu le faible nombre d'années disponibles (3) ni ligne à ligne au hasard — un comté
  donné n'apparaît que dans un seul des trois ensembles train/val/test (voir
  `docs/DATA_CARD.md`, §4).
- **Ablations prévues** :
  - Retirer le NDVI (`m_ndvi=0` pour toutes les lignes) → comparer le RMSE avec/sans.
  - Retirer la météo (`m_meteo=0`) → mesurer la dépendance du modèle à cette modalité (à
    nuancer vu sa granularité grossière actuelle, §B.3.6).
  - Remplacer FiLM+GMU par une simple concaténation → quantifier l'apport du conditionnement
    par comté.
  - Inspecter la valeur moyenne de la porte `g` par modalité, par comté — à mettre en regard
    d'une ANOVA du rendement par comté (à faire une fois les vraies données collectées, voir
    §B.2.5) pour vérifier si la modulation apprise reflète un vrai effet de sol/microclimat.

### B.3.8 Intégration au pipeline (Partie A)

- Nouvelle étape `src/fusion/` (squelette déjà en place, Partie A §11) : contiendra
  l'encodage des modalités et le module de fusion.
- Un stage `fusion` dans `dvc.yaml` (déjà esquissé en commentaire) prendra
  `data/processed/{train,val,test}.csv` en entrée et produira des représentations mises en
  cache (`data/processed/fused_representations.npz`) pour accélérer les essais successifs
  d'architecture de tête.
- `configs/params.yaml` sera étendu (nouvelle section `fusion:`) pour les dimensions
  d'embedding, le taux de modality dropout, et `λ` de la perte auxiliaire — cohérent avec le
  principe « aucun paramètre codé en dur » déjà appliqué en Partie A.
- Le suivi MLflow déjà préparé (`scripts/mlflow_demo.py`, Partie A §11) enregistrera les
  vraies métriques d'entraînement de la Tâche 4.

## Références

Citées dans ce document : [1]-[9] du PDF de l'énoncé (Tâche 3, section 6 « Références de
départ »). Aucune référence externe supplémentaire n'a été ajoutée.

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
