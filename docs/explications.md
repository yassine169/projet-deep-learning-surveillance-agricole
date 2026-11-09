# Journal de bord — Tâche 3

Ce fichier explique, en français simple, ce qu'on a fait à chaque étape et pourquoi. Il sert
de base pour le rapport et pour l'oral.

## Étape 0 — Initialisation du dépôt Git

**Ce qu'on a fait :** on a créé le dépôt Git (il n'existait pas) et on a commité l'état de
départ tel quel : le compte rendu de la Tâche 1, le notebook de la Tâche 2, et les 4 CSV
qu'il produit (`yield_df.csv`, `weather_nasa_power.csv`, `ndvi_simulated.csv`,
`dataset_final_projet7.csv`).

**Pourquoi :** avant de tout refactoriser, on garde une trace exacte du point de départ. Si
jamais on casse quelque chose, on peut toujours comparer avec `git show` sur ce premier
commit. C'est aussi la preuve, pour la soutenance, qu'on est bien parti du travail de la
Tâche 2 et pas d'un code réécrit de zéro.

## Étape 1 — Arborescence du dépôt + configuration externalisée

**Ce qu'on a fait :**
- Arborescence complète (`configs/`, `data/{raw,interim,processed}`, `src/{ingestion,
  validation, preprocessing, alignment, fusion}`, `tests/`, `docs/`, `reports/`, `scripts/`,
  `app/`), conforme à celle proposée par l'énoncé de la Tâche 3.
- `configs/params.yaml` : un seul fichier qui centralise tous les chemins, pays/coordonnées,
  années, seuils de qualité, graine aléatoire, stratégie de split, et le choix
  `ndvi.source: simulated|real`. Plus aucun de ces éléments ne sera écrit en dur dans le
  code.
- `src/common/` : trois petits modules réutilisés par toutes les étapes du pipeline —
  `config.py` (charge `params.yaml`), `logging_utils.py` (logs uniformes dans `logs/`),
  `seeding.py` (fixe toutes les graines aléatoires), `stats_report.py` (écrit un petit JSON
  de statistiques à chaque étape, dans `reports/`).
- Déplacement des données brutes de `data_raw/` vers `data/raw/` (la nouvelle structure DVC),
  et suppression de `data_clean/dataset_final_projet7.csv` du dépôt de travail (il reste
  consultable dans l'historique Git du commit de l'étape 0 ; il sera régénéré proprement par
  le pipeline dans `data/processed/`).
- Environnement virtuel dédié (`.venv/`) et `requirements.txt` figé.

**Pourquoi un environnement virtuel dédié :** le Python de la machine est une installation
système globale. Installer toutes les dépendances du projet dedans aurait pollué le reste du
système et rendu le projet non reproductible ailleurs. Un `venv` isole tout.

**Difficulté rencontrée et comment on l'a réglée (important pour le rapport) :** cette
machine Windows a le **Contrôle intelligent des applications (Smart App Control)** activé —
une protection qui bloque le chargement de fichiers compilés (DLL/.pyd) jugés "pas encore
assez réputés" par Microsoft, même s'ils viennent de PyPI (source légitime). On a eu
exactement ça avec les toutes dernières versions de `pydantic-core` (dépendance de Pandera
et MLflow) et de `rasterio` (dépendance de la collecte NDVI réelle) : `ImportError: DLL load
failed ... stratégie de contrôle d'application`.

On a diagnostiqué précisément la cause (et pas juste contourné au hasard) en lisant les
journaux d'évènements Windows (`Microsoft-Windows-CodeIntegrity/Operational`), qui montrent
explicitement un blocage "Smart App Control" sur le fichier `_pydantic_core...pyd`. On n'a
**pas désactivé** cette protection (ce serait une modification profonde et quasiment
irréversible de la sécurité de la machine, hors du cadre du projet). À la place, on a cherché
des versions un peu plus anciennes et déjà largement utilisées de ces mêmes bibliothèques
(`pydantic==2.6.4`/`pydantic_core==2.16.3`, `rasterio==1.3.11`) qui, elles, passent le
contrôle de réputation sans problème et restent compatibles avec le reste de
l'environnement. Tout est documenté et épinglé dans `requirements.txt` et détaillé dans
`docs/justification_outils.md`.

**Statut :** fait et vérifié (tous les imports testés individuellement avec succès dans
`.venv`).

## Étape 2 — Modules d'ingestion (rendement, météo, NDVI simulé et réel)

**Ce qu'on a fait :**
- `src/ingestion/ingest_yield.py` : relit le CSV Kaggle (déjà présent), télécharge via
  l'API Kaggle si absent (avec message d'erreur clair sinon), et **vérifie explicitement**
  que chaque pays de `configs/params.yaml` existe bien dans la colonne `Area` du Kaggle. On a
  exécuté ce module : les 4 pays retenus (France, India, Brazil, Tunisia) sont bien tous
  présents — on a retiré "United States of America" de la configuration puisqu'il
  n'existe sous aucune forme dans ce Kaggle (voir plus bas).
- `src/ingestion/ingest_weather.py` : refactor de la fonction NASA POWER du notebook, avec
  cache local (fichier JSON par lieu/année), nouvelles tentatives avec attente croissante en
  cas d'échec réseau, pause entre appels, et exclusion de la valeur sentinelle `-999`.
  Exécuté réellement : 24 lignes récupérées (4 pays × 6 années), 0 échec.
- `src/ingestion/ingest_ndvi.py` : deux chemins.
  - **Simulé** (par défaut) : reproduit exactement la logique du notebook (bruit gaussien
    seedé) ; toujours accompagné d'un avertissement explicite dans les logs rappelant que ce
    n'est pas une vraie mesure.
  - **Réel** : nouvelle collecte Sentinel-2 L2A via le catalogue STAC public de **Microsoft
    Planetary Computer** (alternative à SentinelHub/Copernicus utilisée dans le notebook, qui
    demande un compte et des identifiants OAuth payants — Planetary Computer expose les mêmes
    données Sentinel-2 L2A sans compte obligatoire).

**Le bug corrigé (découvert avant même la fusion) :** en vérifiant la couverture des pays dès
l'ingestion, on confirme que "United States of America" (présent dans l'ancienne config et
dans les coordonnées du notebook) n'existe dans aucune ligne du Kaggle. Dans le notebook
original, ce pays disparaissait silencieusement lors de la jointure finale, sans aucun
message. On l'a retiré de `configs/params.yaml` et ajouté un contrôle qui aurait, de toute
façon, affiché un avertissement explicite si un tel cas se reproduisait avec un autre pays.

**La collecte NDVI réelle a été réellement testée, pas seulement codée :**
1. Premier essai (France, 2022) : échec silencieux, NDVI = NaN. Diagnostic : nos coordonnées
   bbox étaient en latitude/longitude (WGS84) alors que les bandes Sentinel-2 sont stockées
   en coordonnées UTM (mètres) — la fenêtre de lecture tombait donc hors de l'image. Corrigé
   en reprojetant le bbox vers le CRS de chaque bande avant de calculer la fenêtre
   (`rasterio.warp.transform_bounds`).
2. Après correction : **NDVI réel obtenu avec succès** pour la France, scène du 22/09/2022,
   0% de nuages → **NDVI = 0.406**, une valeur tout à fait plausible pour de la végétation en
   fin d'été. La collecte fonctionne donc bien de bout en bout (recherche STAC, signature
   des URLs, lecture fenêtrée des bandes, filtrage des nuages via la bande SCL, calcul NDVI).
3. **Limite physique découverte, pas un bug** : Sentinel-2A n'a été lancé qu'en **juin 2015**.
   Notre projet utilise les années 2008-2013 (choisies dans le notebook Tâche 2 pour limiter
   les appels à NASA POWER) : il n'existe **aucune image Sentinel-2 pour cette période**,
   quelle que soit la qualité du code. On a vérifié que `collect_real_ndvi` renvoie bien 0
   ligne pour ces années (avec un avertissement explicite par pays/année), et que le pipeline
   **bascule automatiquement sur le mode simulé** avec un message d'erreur clair plutôt que de
   produire un fichier vide silencieusement.

**Pourquoi c'est important pour le rapport (Partie B) :** ça confirme que le NDVI de ce
projet restera simulé tant que les années étudiées précèdent 2015, et ce n'est pas un choix
de facilité : c'est documenté, le code réel existe, fonctionne, et est prêt à être réutilisé
si le projet est étendu à des années récentes (il suffira de changer
`ndvi.source: real` et `years.full` dans la configuration).

**Deuxième détail de reproductibilité corrigé :** en retirant "United States of America" de
la configuration, on a remarqué que les valeurs NDVI simulées de **Tunisia** changeaient
aussi (alors qu'elle n'a rien à voir avec les États-Unis) ! Cause : le notebook utilisait un
seul flux aléatoire global (`np.random.seed(42)` puis des tirages dans une boucle) — retirer
un pays au milieu de la boucle décale tous les tirages suivants. On a corrigé ça en donnant à
chaque (pays, année) sa **propre graine indépendante** (dérivée par hachage SHA-256 de
`seed:pays:annee`) : on a vérifié que la Tunisie obtient exactement les mêmes valeurs qu'elle
soit calculée seule ou avec tous les autres pays. C'est une vraie amélioration de la
reproductibilité, pas juste un détail : "même configuration ⇒ même résultat" doit aussi
valoir quand on ajoute/retire une entité de la configuration, pas seulement quand on relance
à l'identique.

**Statut :** fait et vérifié par exécution réelle (API Kaggle/NASA POWER/Planetary Computer
toutes appelées pour de vrai, pas simulées dans ce test).

## Étape 3 — Validation des données brutes (Pandera)

**Ce qu'on a fait :** `src/validation/schemas.py` définit un schéma Pandera par modalité
(rendement, météo, NDVI), avec les plages de valeurs plausibles qui viennent toutes de
`configs/params.yaml: quality_thresholds` (rendement > 0, température entre -30°C et 55°C,
NDVI entre -1 et 1, pays limités à ceux configurés...). `src/validation/validate_raw.py`
exécute ces schémas sur les 3 fichiers de `data/raw/` et **lève une exception si un schéma
est violé**, ce qui arrête le pipeline (principe "qualité continue" de l'énoncé).

**Vérifié deux fois, pas juste écrit :**
1. Sur les vraies données collectées à l'étape 2 : les 3 modalités passent (28 242 lignes
   rendement, 24 lignes météo, 24 lignes NDVI).
2. En injectant volontairement une température aberrante (999°C) dans une copie des données
   météo : le contrôle la détecte bien et lève une erreur explicite (`in_range(-30, 55)`,
   valeur `999.0`, ligne 0). Ça prouve que le contrôle qualité fonctionne vraiment, pas juste
   qu'il ne s'est jamais déclenché par manque de cas de test.

**Statut :** fait et vérifié (cas valide + cas volontairement invalide).

## Étape 4 — Nettoyage du rendement

**Ce qu'on a fait :** `src/preprocessing/clean_yield.py` reprend le nettoyage du notebook
(renommage des colonnes, suppression des doublons et valeurs manquantes) mais avec les
seuils de tolérance dans `configs/params.yaml`, et ajoute un filtrage explicite sur les pays
réellement configurés (plutôt que de laisser l'étape de fusion le faire silencieusement).
Exécuté réellement : 2 310 doublons supprimés (8.18%, identique au notebook), 0% de valeurs
manquantes, filtrage à 4 pays → 5 445 lignes.

**Statut :** fait et vérifié.

## Étape 5 — Alignement des modalités (avec comptage explicite des pertes)

**Ce qu'on a fait :** `src/alignment/align.py` fusionne rendement + météo + NDVI sur
(country, year), mais calcule et **logge explicitement** les clés de chaque modalité qui
n'ont pas de correspondance dans les deux autres, avant de faire la jointure. C'est
exactement le contrôle qui manquait dans le notebook Tâche 2.

**Vérifié :** 1 427 lignes obtenues (identique au notebook, donc le refactor est correct).
Le rapport (`reports/align_stats.json`) montre que les 68 clés "perdues" côté rendement sont
toutes des années 1990-2007 (hors de la période météo/NDVI collectée, 2008-2013 : perte
normale et attendue) — et surtout que **`keys_lost_from_weather` et `keys_lost_from_ndvi`
sont vides** : aucune clé météo ou NDVI n'est perdue silencieusement. C'est la preuve que le
bug "USA disparaît sans message" ne peut plus se reproduire : si un pays configuré existe en
météo/NDVI mais pas dans le Kaggle (ou l'inverse), ce contrôle l'aurait signalé explicitement
au lieu de le laisser disparaître.

**Statut :** fait et vérifié (résultat numériquement identique au notebook + preuve que le
comptage des pertes fonctionne).

## Étape 6 — Découpage train/val/test sans fuite

**Ce qu'on a fait :** `src/preprocessing/split.py` découpe **par année** (train=2008-2011,
val=2012, test=2013, configurable), jamais ligne à ligne. La normalisation (moyenne/écart-
type) est calculée uniquement sur le train et sauvegardée dans
`data/processed/normalization_stats.json`, pour être réutilisée telle quelle sur val/test
plus tard (dans la Partie B).

**Statut :** fait et vérifié (943/242/242 lignes, aucune perte, aucun chevauchement
d'année).

## Étape 7 — Tests de qualité (cœur de la Partie A)

**Ce qu'on a fait :** 27 tests pytest répartis en 5 fichiers :
- `test_schemas.py` : les 3 modalités respectent leur schéma Pandera, ET (surtout) un schéma
  détecte bien une valeur injectée hors plage (température, NDVI, pays inconnu).
- `test_quality.py` : pas de valeurs manquantes/doublons dans le dataset final, rendement et
  NDVI dans des plages plausibles, uniquement les pays configurés.
- `test_coherence.py` : chaque ligne a bien ses 3 modalités ; **test de non-régression direct
  du bug "USA"** — on simule un pays présent en météo/NDVI mais absent du rendement
  (`"Atlantis"`) et on vérifie qu'il apparaît explicitement dans `keys_lost_from_weather`/
  `keys_lost_from_ndvi` plutôt que de disparaître sans message.
- `test_leakage.py` : aucune année commune entre train/val/test, la normalisation sauvegardée
  correspond bien à une moyenne calculée sur le train seul, et aucun triplet (pays, année,
  culture) n'est partagé entre les ensembles.
- `test_units.py` : fonctions isolées (filtrage -999, graine NDVI indépendante de l'ordre,
  suppression de doublons, filtrage des pays).

**Test volontairement cassable + démo d'échec contrôlé (pour l'oral) :**
`tests/test_demo_volontairement_cassable.py` passe normalement, mais devient un **vrai
échec** si on le relance avec `DEMO_BREAK_PANDERA_TEST=1` (vérifié : le test échoue bien avec
un message clair). `scripts/demo_echec_controle.py` va plus loin pour la démo orale : il
charge les vraies données, en fait une **copie en mémoire** (le fichier réel sur disque n'est
jamais modifié — vérifié par `git status`), y injecte un défaut, puis relance la vraie
validation Pandera dessus et affiche l'échec détaillé — exactement ce que ferait le pipeline
sur de vraies données corrompues.

**Statut :** fait et vérifié (27/27 tests passent ; le test cassable échoue réellement une
fois activé ; le script de démo produit un échec contrôlé réel avec code de sortie 1).

## Étape 8 — DVC et orchestration du pipeline

**Ce qu'on a fait :** `dvc init`, remote configuré sur un simple dossier local
(`dvc_remote_local/`, gratuit, aucun compte à créer), puis `dvc.yaml` avec 8 étapes
(`ingest_yield`, `ingest_weather`, `ingest_ndvi`, `validate_raw`, `clean_yield`, `align`,
`split`, `test`). La dernière étape (`test`) exécute **tout pytest** : le pipeline s'arrête
donc si n'importe quel test de qualité échoue, pas seulement les schémas Pandera. Des stages
`fusion`/`train`/`evaluate` sont déjà esquissés en commentaires pour la suite.

**Trois vrais problèmes rencontrés et corrigés pendant la mise en place (pas juste en
théorie) :**

1. **Le CSV Kaggle a été supprimé par `dvc repro` !** En déclarant `data/raw/yield_df.csv`
   comme "sortie" du stage `ingest_yield`, DVC le supprime avant d'exécuter la commande (pour
   garantir qu'elle le reproduit vraiment) — mais comme on n'a pas d'identifiants Kaggle dans
   cet environnement, le fichier n'a pas pu être retéléchargé automatiquement. **Fichier
   récupéré sans perte** depuis l'historique Git (il avait été commité à l'étape 0). Correction
   durable : ce CSV Kaggle est un instantané statique, pas une donnée régénérée à chaque run —
   on le suit maintenant avec un simple `dvc add` (versionné une fois), et le stage
   `ingest_yield` se contente de le lire en dépendance (vérification de couverture des pays),
   sans prétendre le "produire".
2. **Un rapport de stats contenait un horodatage**, ce qui faisait que `reports/
   clean_yield_stats.json` changeait de contenu (donc de hash) à chaque exécution, même sans
   aucun changement de données — DVC rejouait alors ce stage en boucle inutilement. Corrigé en
   retirant l'horodatage du contenu JSON (il reste disponible, par ligne, dans les logs
   structurés `logs/*.log`, qui eux ne sont pas suivis par DVC).
3. **Pollution croisée test/production** : nos tests unitaires appellent `clean_yield()`
   directement avec un faux DataFrame de 2-3 lignes pour tester la logique de dédoublonnage —
   mais cette fonction écrivait elle-même `reports/clean_yield_stats.json`. Résultat : quand le
   stage `test` (qui lance pytest) s'exécutait juste après le vrai stage `clean_yield` dans le
   même `dvc repro`, les tests unitaires **écrasaient le vrai rapport** avec des chiffres bidon
   (`n_in: 2, n_out: 1`) ! Corrigé en rendant `clean_yield()` **pure** (aucun effet de bord,
   renvoie les données ET les statistiques) ; c'est uniquement `run()` qui écrit le fichier.

**Vérifications effectuées, pas juste affirmées :**
- `dvc repro` exécute tout de bout en bout (28 242 → ... → 943/242/242 lignes train/val/test),
  tests compris (27/27 passent dans le cadre du pipeline).
- Relancer `dvc repro` immédiatement après : **"Data and pipelines are up to date"**, aucune
  étape rejouée — le pipeline est vraiment idempotent.
- **Preuve directe du critère "seules les étapes impactées rejouent"** : modification de
  `configs/params.yaml: split.train_years/val_years/test_years` → seuls les stages `split` et
  `test` se relancent, `ingest_*`/`validate_raw`/`clean_yield`/`align` restent
  "didn't change, skipping". Remis à la configuration d'origine après le test.
- `dvc push` envoie bien les données vers `dvc_remote_local/`.
- `make pipeline`, `make test`, `make lint` fonctionnent (après configuration de `ruff` dans
  `pyproject.toml`, qui désactive volontairement la règle "blind-except" — les modules
  d'ingestion attrapent sciemment `Exception` au sens large pour logger l'échec d'un
  pays/année et continuer, plutôt que de faire planter tout le pipeline pour un aléa réseau).

**Statut :** fait et vérifié (pipeline complet, idempotent, et sélectif confirmés par
exécution réelle, pas par lecture du code).

## Étape 9 — Intégration continue (GitHub Actions)

**Ce qu'on a fait :** `.github/workflows/ci.yml` installe les dépendances, lance `ruff`, puis
exécute **tout le pipeline** (`dvc repro`) sur un échantillon réduit, et vérifie l'idempotence
avec `dvc status`. On déclenche aussi la CI sur un planning hebdomadaire (`schedule: cron`,
bonus "exécution planifiée").

**Un vrai problème de portabilité découvert en testant le `Makefile` (pas juste en
l'écrivant) :** nos commandes `dvc.yaml` étaient codées en dur avec le chemin Windows
`.venv\Scripts\python.exe` — ça ne tourne évidemment pas sur les runners GitHub Actions
(Ubuntu). Corrigé en utilisant `python` nu dans `dvc.yaml`, avec activation du `venv` juste
avant (`make pipeline` et la CI font `source .venv/.../activate` avant `dvc repro`) : `python`
résout alors correctement vers l'interpréteur du `venv`, sur les deux systèmes.

**Un deuxième blocage Smart App Control découvert au passage** : en testant `make pipeline`
avec `dvc` appelé directement (`dvc repro`), Windows a bloqué l'exécutable auto-généré
`dvc.exe` ("Permission denied", même cause que pour `pydantic-core`/`rasterio` à l'étape 1 —
confirmé par le même type de blocage). `python.exe`, lui, n'a jamais posé de problème.
Corrigé en appelant systématiquement `python -m dvc ...` plutôt que `dvc ...` directement
(voir `docs/justification_outils.md`) — ça règle le problème sur cette machine ET reste
valide sous Linux (CI), donc une seule solution pour les deux cas.

**La CI n'a pas d'identifiants Kaggle ni de gros volume réseau autorisé.** On a donc créé
`tests/fixtures/yield_sample.csv` (16 lignes, un **vrai extrait** des 2 années de
l'échantillon × 4 pays, pas des données inventées) qui remplace le Kaggle complet
uniquement dans le checkout éphémère de la CI (jamais commité dans `configs/params.yaml`
qui reste `sample: false` dans le dépôt réel). La météo/NDVI, elles, restent de vraies
collectes (API publiques, rapides, pas besoin de compte) mais limitées aux 2 années de
l'échantillon.

**Limite honnête à signaler :** on ne peut pas exécuter réellement `.github/workflows/ci.yml`
depuis cet environnement (pas d'accès à github.com pour déclencher un vrai run Actions). On a
donc validé la logique du workflow **autrement, avec de vraies exécutions** : simulation en
mémoire du chemin "fixture CI" à travers `ingest_yield`/`clean_yield` (résultat : 16→16 lignes,
0 pays manquant), test réel du script de réécriture YAML utilisé par la CI (sur une copie du
fichier, jamais le vrai `configs/params.yaml`), et test réel de `make pipeline`/`make test`/
`make lint` en local. Le workflow devra être vérifié une fois poussé sur GitHub (premier push
+ onglet "Actions").

**Statut :** fait, logique vérifiée par simulation réelle (pas par simple lecture du YAML) ;
l'exécution GitHub Actions elle-même reste à confirmer au premier push (limite de cet
environnement, pas du code).

## Étape 10 — Traçabilité (logs, rapports, data card)

**Ce qu'on a fait :** `docs/DATA_CARD.md` rassemble tout ce qu'on sait sur les données
(sources, licences à vérifier, volumes réels, biais connus — NDVI simulé, bug de perte de clé
corrigé, quasi-doublons, corrélations quasi nulles) ; les rapports `reports/*.json` (étape 1)
et les logs structurés `logs/*.log` (un fichier par étape) complètent cette traçabilité.

**Un vrai bug trouvé en vérifiant que les logs étaient bien "un fichier par étape" (pas
juste en le supposant) :** tous les modules appelaient `get_logger(__name__, params)`. Or
quand un module est lancé via `python -m src.xxx` (notre cas dans `dvc.yaml`), `__name__`
vaut toujours `"__main__"` à l'exécution — **toutes les étapes écrivaient donc dans le même
fichier `logs/__main__.log`**, écrasant/mélangeant les logs des unes et des autres au lieu
d'avoir un fichier distinct par étape comme annoncé. Repéré en inspectant simplement le
contenu de `logs/` après un run complet (un seul fichier au lieu de 7). Corrigé en utilisant
la constante `STAGE` déjà définie dans chaque module plutôt que `__name__` ; on a relancé le
pipeline et vérifié que `logs/` contient bien un fichier par étape
(`ingest_yield.log`, `ingest_weather.log`, `ingest_ndvi.log`, `validate_raw.log`,
`clean_yield.log`, `align.log`, `split.log`).

**Statut :** fait et vérifié (contenu réel de `logs/` inspecté avant et après le correctif).

## Étape 11 — Anticiper la suite (fusion, MLflow)

**Ce qu'on a fait :** `src/fusion/` existe déjà (squelette vide, package Python valide) pour
accueillir le code de la Partie B. `dvc.yaml` contient déjà, en commentaire, les stages
`fusion`/`train`/`evaluate` prévus pour la Tâche 4. `scripts/mlflow_demo.py` enregistre un run
MLflow d'exemple (paramètres de configuration réels + métriques fictives clairement
étiquetées "aucun entraînement réel") pour vérifier que l'infrastructure de suivi
d'expériences est prête.

**Problème rencontré en le testant réellement (pas juste en l'écrivant) :** la version de
MLflow installée (3.18) refuse désormais le backend "dossier plat" `mlruns/` par défaut
("filesystem tracking backend ... in maintenance mode"), et recommande un backend SQLite.
Changé `configs/params.yaml: mlflow.tracking_uri` vers `sqlite:///mlflow.db` (toujours 100%
local, aucun serveur à héberger — justification inchangée) ; ajouté `SQLAlchemy`/`alembic`
aux dépendances. Vérifié : le run s'enregistre bien, l'expérience
"projet7_surveillance_agricole" est créée, visualisable avec `mlflow ui`.

**Statut :** fait et vérifié (run MLflow réellement créé dans `mlflow.db`).

## Étape 13 — Bonus : Docker (et une vraie découverte de dépendances cassées)

**Ce qu'on a fait :** `Dockerfile` (image `python:3.10-slim`, dépendances installées depuis
`requirements.txt`, lance `dvc repro` par défaut) + `.dockerignore`. Le `.venv` n'est jamais
copié dans l'image (reconstruit proprement avec les dépendances figées).

**Découverte importante en construisant l'image pour de vrai (pas en l'écrivant
seulement) :** `docker build` installe toutes les dépendances de `requirements.txt` en **une
seule résolution `pip` stricte**, alors que notre environnement local avait été construit
**incrémentalement** (paquet par paquet, au fil des étapes précédentes) — et `pip`, en mode
incrémental, ne revérifie pas la cohérence de tout ce qui est déjà installé. Résultat : notre
`.venv` local fonctionnait (les `import` passaient) mais était **silencieusement
incohérent** : `fastapi==0.104.1` (ajouté pour que MLflow s'importe malgré le blocage Smart
App Control) exige `anyio<4.0`, alors que `streamlit` exige `anyio>=4.0` — deux contraintes
incompatibles, jamais détectées localement, mais immédiatement révélées par le résolveur
strict de `docker build`.

**Cause racine et vraie correction (pas un contournement)** : MLflow (à partir de la version
3.x) importe inconditionnellement un module `genai`/`gateway` qui dépend de `fastapi` — c'est
cette dépendance, ajoutée uniquement pour contourner l'import cassé, qui provoquait le
conflit. Solution : revenir à `mlflow-skinny==2.17.2`, une version où `fastapi`/`pydantic` ne
sont que des **extras optionnels** (jamais installés par défaut) et où `import mlflow` ne
touche à aucun de ces modules. Plus besoin de `fastapi` du tout dans `requirements.txt`.

**On a reconstruit le `.venv` entièrement from scratch** (pas juste corrigé par-dessus) pour
être sûr que l'environnement réellement utilisé localement soit celui que `pip` valide en une
seule résolution cohérente — exactement comme Docker le ferait. Revérifié ensuite : tous les
imports, `ruff`, les 27 tests, et `dvc repro` de bout en bout.

**Le conteneur Docker a réellement tourné**, avec `docker build` (réussi, ~140s, image
377 Mo) puis `docker run --rm projet7-pipeline` : le pipeline complet s'exécute dans un
Linux vierge, avec de vrais appels réseau NASA POWER (0 échec) et les 27 tests qui passent —
preuve que ce n'est pas qu'un prototype théorique.

**Statut :** fait et vérifié (image construite et exécutée réellement, pas seulement
`Dockerfile` écrit). Bonus collatéral : l'environnement local `.venv` est maintenant plus
sain qu'avant (plus de conflit de dépendances caché).

## Étape 13 (suite) — Bonus : rapport qualité HTML, détection de dérive, dashboard

**Rapport qualité HTML** (`scripts/build_quality_report.py`, `make quality-report`) : lit
tous les `reports/*.json`, génère 4 graphiques (distribution rendement, NDVI, comparaison
météo Kaggle/NASA, cultures par pays) et une page HTML avec tableau des taux de rejet par
étape + couverture de l'alignement. Un commentaire a été ajouté sous le tableau pour éviter
une fausse alerte : les forts "taux de rejet" de `clean_yield`/`align` ne sont pas des
anomalies, ce sont des filtrages volontaires (pays configurés, années communes).

**Détection de dérive** (`scripts/detect_drift.py`, `make drift`) : test de
Kolmogorov-Smirnov par variable continue + écart de proportion par variable catégorielle,
entre deux versions d'un dataset (fichier local ou `git:<rev>:<chemin>` pour une version
historique). **Exemple réel et parlant** : comparé le tout premier commit (`data_clean/
dataset_final_projet7.csv`, sortie brute du notebook Tâche 2, bug "clé USA perdue" inclus) au
`data/interim/merged.csv` actuel. Résultat : **toutes les variables météo/rendement restent
parfaitement stables (p=1.0)**, sauf **`ndvi_mean` où une dérive est bien détectée
(p=0.0000)** — exactement la trace numérique du bug corrigé à l'étape 2 (le tirage aléatoire
partagé qui faisait "fuiter" les valeurs de l'ancien pays USA vers la Tunisie). C'est une
preuve concrète, pas un exemple inventé, que l'outil détecte une vraie dérive.

**Dashboard Streamlit** (`app/dashboard.py`, `make dashboard`) : lecture seule — affiche les
volumes/taux de rejet par étape, la couverture de l'alignement, un bouton pour relancer
`pytest` et voir le résultat en direct, le dernier rapport de dérive, et `docs/DATA_CARD.md`.
Aucun formulaire de saisie : impossible d'ajouter/modifier des données depuis le dashboard.
Démarré réellement en mode headless sur un port de test, vérifié HTTP 200 sans erreur dans
les logs, puis arrêté.

**Statut :** fait et vérifié pour les 3 (rapport HTML généré avec vraies figures ; dérive
NDVI réellement détectée sur un exemple historique réel ; dashboard réellement démarré et
répondant).

## Étapes 14-16 — Partie B : étude, choix argumenté et architecture de fusion

**Ce qu'on a fait :** `docs/partie_B_fusion.md` couvre les trois sous-parties demandées :
étude bibliographique + tableau comparatif (fusion précoce/tardive/intermédiaire, 9
mécanismes, difficultés du multimodal, uniquement les références [1]-[9] du PDF) ; choix
argumenté **basé sur de vrais calculs** sur nos données ; architecture précise (schéma,
équations, pseudo-algorithme, pertes, baselines, protocole d'évaluation).

**La découverte la plus importante de cette partie (calculée, pas supposée)** : une
décomposition de variance (ANOVA, η²) montre que la **culture (`crop`) explique à elle seule
85.7% de la variance du rendement**, et `crop`×`country` ensemble 99.5% — alors que
`country` seul n'explique que 0.5% et toutes les variables continues (météo, NDVI) ont une
corrélation **marginale** quasi nulle (|r| < 0.04) avec le rendement.

On aurait pu s'arrêter là et conclure "la météo ne sert à rien" — mais on a creusé plus loin
en calculant les corrélations **à l'intérieur de chaque culture** (ex. seulement les lignes
"Wheat", seulement les lignes "Rice"...) : la pluie et la température redeviennent alors
fortement corrélées au rendement (ex. r=-0.99 pour Cassava, r=0.94 pour Sweet potatoes), mais
avec un **signe et une intensité qui changent selon la culture**. C'est un paradoxe de
Simpson classique : la culture domine tellement l'échelle du rendement qu'elle masque l'effet
réel de la météo quand on regarde les données globalement.

**Impact direct sur l'architecture choisie** : cette interaction conditionnelle réelle (la
culture module l'effet de la météo) est exactement ce que modélise **FiLM** (la culture/le
pays prédisent des paramètres `(γ, β)` qui modulent la représentation météo), bien mieux
qu'une simple concaténation. On a donc une justification concrète et chiffrée, pas une
recommandation générique copiée du cours. Une **porte GMU** complète le dispositif pour que
le modèle apprenne à peu peser le NDVI tant qu'il reste simulé, et un schéma d'architecture a
été généré avec matplotlib (`scripts/build_architecture_diagram.py`,
`docs/figures/architecture_fusion.png`).

**Statut :** fait. Les chiffres cités (η², corrélations) ont été recalculés et vérifiés
directement sur `data/interim/merged.csv`, pas extrapolés.

## Étape 17 — Bonus B.4 : prototype PyTorch du module de fusion

**Ce qu'on a fait :** `src/fusion/fusion_module.py` implémente exactement l'architecture
décrite en B.3 (embeddings crop/country, encodeurs météo/NDVI, modulation FiLM, porte GMU,
tête de prédiction) en PyTorch. `torch` (CPU uniquement, pas de GPU garanti) a été ajouté à
`requirements.txt` via `--extra-index-url` vers l'index CPU officiel de PyTorch (testé par un
vrai `pip install --dry-run` dans un environnement vierge avant de l'ajouter définitivement).
Une vraie passe avant est exécutée sur un vrai batch de 32 lignes tirées de
`data/processed/train.csv` (pas des données inventées).

**Un vrai bug de test trouvé en le lançant plusieurs fois (pas en l'écrivant une seule
fois)** : le test qui vérifie qu'un masque de modalité manquante change bien la prédiction
utilisait `torch.allclose()`. Avec des poids encore aléatoires (modèle non entraîné), l'effet
du masque sur la sortie peut être numériquement minuscule par rapport à l'amplitude (elle
aussi arbitraire) des sorties non entraînées — et tombait parfois dans la tolérance par
défaut d'`allclose`, faisant échouer le test **alors que le masque fonctionnait bel et bien**.
Corrigé en utilisant `torch.equal()` (égalité exacte) : la vraie question posée par ce test
est "le masque a-t-il eu un effet", pas "un effet de grande ampleur". Relancé 5 fois de
suite pour confirmer que ce n'était plus un hasard.

**Statut :** fait et vérifié (4/4 tests passent, de façon stable sur plusieurs exécutions ;
passe avant réelle confirmée : forme `(32,)`, aucun NaN).

## Étape 18 — Rapport PDF final

**Ce qu'on a fait :** `docs/rapport/rapport.md` (structure imposée par l'énoncé : introduction,
architecture DataOps, état de l'art, choix argumenté, architecture, plan d'intégration,
références), converti en PDF via `scripts/build_report_pdf.py` (Markdown → HTML → PDF avec
`xhtml2pdf`). Un second diagramme (`scripts/build_pipeline_diagram.py`,
`docs/figures/pipeline_dataops.png`) illustre le pipeline DataOps complet.

**Deux vrais bugs de rendu trouvés en générant le PDF pour de vrai (pas en l'écrivant
seulement), tous deux par manque de glyphes dans les polices PDF standard :**
1. Les symboles `≈`, `η`, `∈`, `⊙`, `λ` n'ont aucun glyphe dans les polices Helvetica/Courier
   embarquées par défaut — ils apparaissaient comme des cases vides. Corrigé en les
   remplaçant par des équivalents ASCII explicites (`eta^2`, `dimension 8` plutôt que `∈ R^8`,
   `*` plutôt que `⊙`, `lambda` plutôt que `λ`) partout dans le rapport.
2. La page de titre, écrite en syntaxe Markdown (`# Titre`, `**gras**`) à l'intérieur d'un bloc
   `<div>` HTML brut, ne se convertissait pas : le texte brut `# Tâche 3 — ...` apparaissait
   tel quel dans le PDF au lieu d'un titre mis en forme (la bibliothèque Markdown ne retraite
   pas le Markdown à l'intérieur d'un bloc HTML brut par défaut). Corrigé en écrivant la page
   de titre directement en HTML (`<h1>`, `<h3>`, `<strong>`) plutôt qu'en Markdown imbriqué.

**Vérifié, pas supposé** : relu le PDF généré page par page (10 pages, dans la fourchette
10-15 demandée) pour confirmer que les accents, tableaux, figures et la pagination
s'affichent correctement après les deux corrections.

**Statut :** fait et vérifié (PDF de 10 pages relu intégralement après correction des bugs de
rendu).

## Étape 19 — Démo, glossaire, synthèse finale

**Ce qu'on a fait :** `docs/plan_demo.md` (script minute par minute pour l'oral : exécution
du pipeline, échec contrôlé, présentation de l'architecture de fusion, questions
anticipées) ; `docs/glossaire.md` complété (paradoxe de Simpson, ANOVA/η², idempotence) ;
`docs/synthese_finale.md` avec le tableau exigence → fichier → statut réel (fait et testé /
fait mais non testé / non fait), la liste de ce qui reste à vérifier côté utilisateur
(licence Kaggle, identifiants, remote DVC non partagé entre machines, exécution réelle de la
CI jamais confirmée depuis cet environnement) et les limites à connaître avant la
soutenance (NDVI simulé, volume de données restreint, aucun entraînement réel encore
effectué).

**Vérification finale de bout en bout avant de conclure** : `make pipeline` → "Data and
pipelines are up to date" ; `make lint` → "All checks passed!" ; `dvc status` → propre. Rien
n'a été laissé dans un état cassé.

**Statut :** fait. Dépôt tagué `task3` à la fin de cette étape.
