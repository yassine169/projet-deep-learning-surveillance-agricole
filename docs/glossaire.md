# Glossaire (pour l'oral et le rapport)

**DataOps** — Appliquer aux données les bonnes pratiques du DevOps logiciel : automatisation,
tests, versionnement, observabilité. Au lieu de "coder une fois et espérer que ça marche",
chaque étape de préparation des données est testée et rejouable.

**Pipeline** — Suite d'étapes automatiques (ingestion → nettoyage → fusion → découpage →
export) où la sortie d'une étape est l'entrée de la suivante. Une seule commande
(`dvc repro`) relance tout, dans le bon ordre.

**DVC (Data Version Control)** — Outil qui fait pour les données ce que Git fait pour le
code : garder un historique des versions, sans mettre les gros fichiers dans Git (Git
garderait tout l'historique en double, ce qui devient énorme).

**Pandera** — Bibliothèque qui vérifie qu'un tableau pandas respecte un schéma attendu
(colonnes, types, valeurs dans une plage plausible). Si une ligne ne respecte pas le schéma,
le pipeline peut s'arrêter au lieu de laisser passer une donnée invalide.

**Fuite de données (data leakage)** — Quand une information du jeu de test "fuite" dans
l'entraînement, le modèle semble très bon à l'évaluation mais échoue en conditions réelles.
Exemple concret de ce projet : le même couple (pays, année) apparaît dans plusieurs lignes
(une par culture) ; un découpage aléatoire mettrait des lignes quasi identiques en train ET
en test.

**Dérive (data drift)** — Quand la distribution des données change entre deux versions (par
exemple de nouvelles années collectées) au point que le modèle entraîné sur l'ancienne
version devient moins pertinent. On la détecte en comparant statistiquement deux versions
du dataset (test de Kolmogorov-Smirnov pour les variables continues, comparaison de
proportions pour les catégories).

**Fusion précoce** — On combine les données brutes ou leurs caractéristiques avant même
d'entraîner le modèle (ex. concaténer toutes les colonnes dans un seul tableau).

**Fusion tardive** — On entraîne un modèle séparé par modalité, puis on combine seulement
leurs prédictions finales (vote, moyenne, ou un petit modèle "stacking" par-dessus).

**Fusion intermédiaire** — Chaque modalité a son propre encodeur (réseau qui transforme la
donnée brute en vecteur de caractéristiques), et ce sont ces vecteurs ("représentations
latentes") qui sont combinés à l'intérieur du réseau, avant la prédiction finale.

**GMU (Gated Multimodal Unit)** — Mécanisme de fusion qui apprend, pour chaque exemple, un
"portail" (une pondération entre 0 et 1) qui décide combien chaque modalité doit peser dans
la combinaison finale. Utile quand une modalité est parfois peu fiable ou peu informative.

**FiLM (Feature-wise Linear Modulation)** — Une modalité "module" une autre : elle apprend
deux vecteurs (un facteur multiplicatif et un décalage additif) appliqués aux
caractéristiques de l'autre modalité, plutôt que de simplement les concaténer.

**Modality dropout** — Pendant l'entraînement, on masque volontairement une modalité au
hasard sur certains exemples pour forcer le modèle à rester robuste quand une donnée manque
en production.

**Attention croisée** — Mécanisme où une modalité "interroge" une autre pour savoir quelles
parties regarder (ex. quelle zone de l'image correspond à quelle partie du texte). Demande
en général plus de données et de calcul qu'une simple concaténation.

**MLflow** — Outil qui enregistre automatiquement les paramètres, métriques et artefacts de
chaque essai d'entraînement, pour pouvoir comparer les expériences plus tard.

**CI (Intégration Continue)** — À chaque `git push`, un service (ici GitHub Actions) installe
le projet, lance les tests et une version réduite du pipeline automatiquement, pour attraper
les régressions avant qu'elles n'arrivent en production.

**Smart App Control (Contrôle intelligent des applications)** — Protection Windows qui
bloque l'exécution de fichiers (y compris des bibliothèques Python compilées) jugés pas
assez "réputés". Rencontrée sur cette machine avec certaines versions de `pydantic-core` et
`rasterio` — voir `docs/explications.md` (étape 1) et `docs/justification_outils.md`.

**Paradoxe de Simpson** — Quand une tendance observée sur l'ensemble des données s'inverse
ou disparaît dès qu'on regarde séparément des sous-groupes (ici : la météo semble sans lien
avec le rendement globalement, mais est fortement corrélée **à l'intérieur de chaque
culture**, avec un signe qui change selon la culture). Signale qu'une variable catégorielle
(ici `crop`) domine tellement l'échelle de la cible qu'elle masque l'effet réel des autres
variables — voir `docs/partie_B_fusion.md` §B.2.2.

**ANOVA / η² (eta carré)** — Méthode statistique qui décompose la variance totale d'une
variable (ici le rendement) en une part expliquée par un facteur catégoriel (ex. la culture)
et une part résiduelle. η² proche de 1 = le facteur explique presque toute la variance.

**Idempotence (d'un pipeline)** — Relancer la même commande sans rien changer ne doit rien
reproduire d'inutile : DVC compare les empreintes (hash) des dépendances et paramètres de
chaque étape, et ne rejoue que celles dont quelque chose a réellement changé.
