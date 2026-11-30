# Justification des choix d'outils

Ce document justifie chaque outil retenu pour le pipeline DataOps : simplicité, adéquation
au volume de données du projet (quelques milliers de lignes, pas de gros volumes), et
contraintes matérielles (pas de GPU garanti, machine Windows avec protections de sécurité
actives — voir plus bas).

| Besoin | Outil retenu | Alternatives considérées | Pourquoi ce choix |
|---|---|---|---|
| Environnement Python | `venv` + `requirements.txt` figé | conda, Docker pour tout | `venv` est inclus avec Python, suffisant pour un seul projet, pas de gestionnaire de paquets supplémentaire à installer. Docker est utilisé en plus (bonus), mais pas comme environnement de dev principal (plus lent à itérer). |
| Versionnement des données | DVC + remote local | Git LFS, LakeFS | Git LFS est déconseillé par l'énoncé pour les gros volumes et facture le stockage chez GitHub. LakeFS demande un serveur à héberger. DVC fonctionne avec un simple dossier comme remote (gratuit, pas de compte cloud nécessaire), suffisant pour le volume du projet (~quelques Mo). |
| Orchestration | `dvc.yaml` (stages) + `Makefile` | Airflow, Prefect, Dagster | Airflow/Prefect/Dagster sont pensés pour des pipelines avec planification complexe et plusieurs environnements d'exécution — largement surdimensionnés ici. DVC pipelines fait exactement ce qu'il faut (dépendances entre étapes, cache, rejoue seulement ce qui a changé) et est déjà utilisé pour le versionnement des données : un seul outil pour les deux besoins. |
| Validation des données | Pandera + pytest | Great Expectations | Great Expectations est plus riche mais beaucoup plus lourd à configurer (suites JSON, data context) pour un seul jeu de données tabulaire. Pandera s'écrit directement en Python, proche de pandas, largement suffisant ici. |
| Configuration | YAML brut + petit loader Python (`src/common/config.py`) | Hydra, OmegaConf | Hydra/OmegaConf apportent la composition de configs multiples et le "config override" en ligne de commande — utile pour de nombreuses expériences de ML, disproportionné pour un seul fichier `params.yaml` d'une trentaine de clés. Un simple `yaml.safe_load` suffit et reste lisible par tout le monde. |
| Intégration continue | GitHub Actions | GitLab CI | Le dépôt est pensé pour GitHub (gratuit pour dépôts publics/étudiants, déjà familier). |
| Suivi d'expériences | MLflow (tracking local, `sqlite:///mlflow.db`) | Weights & Biases | W&B nécessite un compte et envoie les métriques vers un service externe. MLflow en local suffit pour préparer la Tâche 4 sans dépendance réseau ni compte à créer (backend SQLite plutôt que le dossier `mlruns/` brut : la version installée place ce dernier en maintenance, voir `docs/explications.md` étape 11). |
| Rapport de qualité HTML (bonus) | Script maison (Jinja2 + matplotlib) | ydata-profiling / pandas-profiling | Ces bibliothèques de profiling généraliste sont lourdes (beaucoup de dépendances) et produisent un rapport générique. Un script dédié donne un contrôle total sur ce qui est montré (taux de rejet par étape, couverture des clés, dérive), directement branché sur les JSON de `reports/` déjà produits par le pipeline. |
| PDF final | Markdown → HTML → PDF via `xhtml2pdf` | pandoc, weasyprint | `pandoc` n'est pas installé sur la machine (pas de droits admin pour l'installer facilement). `weasyprint` nécessite des bibliothèques système GTK/Pango pénibles à installer sous Windows. `xhtml2pdf` est pur Python (installable par `pip` seul) et suffisant pour un rapport texte + figures + tableaux. |
| Diagrammes d'architecture | matplotlib (boîtes/flèches, PNG) | Mermaid (mermaid-cli), Graphviz | `mermaid-cli` nécessite Node + Chromium (téléchargement lourd) et Graphviz un binaire système à installer. matplotlib est déjà une dépendance du projet et suffit pour des schémas boîtes/flèches simples. |
| Dashboard de suivi (bonus) | Streamlit | Dash, Panel | Streamlit est le plus rapide à écrire pour une page de lecture seule (quelques fonctions `st.*`), déjà dans l'écosystème data du projet. |
| Prototype de fusion (bonus B.4) | PyTorch | TensorFlow/Keras | PyTorch était déjà installé sur la machine et est l'outil utilisé en cours ; pas de bénéfice à changer pour ce prototype ponctuel. |
| Rendement (réel) | API **USDA NASS QuickStats** | Dataset Kaggle statique (ancienne version) | Le Kaggle statique ne pouvait pas être étendu à de nouvelles années/comtés et ne permettait pas une vraie granularité par comté. USDA NASS QuickStats est une API publique officielle (gouvernement américain), gratuite, avec une clé personnelle simple à obtenir, et donne un vrai rendement par comté et par année — condition nécessaire pour avoir une collecte 100% réelle bout en bout. |
| Collecte NDVI réelle | **Google Earth Engine** (`earthengine-api`) | `pystac-client` + `planetary-computer` + `rasterio` (ancienne version) | L'ancienne approche (Microsoft Planetary Computer) fonctionnait mais n'était pas directement compatible avec le flux de référence fourni pour ce projet (masquage par culture via `USDA/NASS/CDL`, agrégation par comté via `reduceRegions`), qui est nativement un script Earth Engine. Earth Engine est gratuit pour un usage recherche/non commercial, et permet de calculer directement des statistiques agrégées par zone (comté) côté serveur, sans télécharger et traiter des rasters bruts localement (plus simple et plus rapide que l'approche STAC + rasterio précédente pour ce cas d'usage précis). **Contrepartie** : nécessite un projet Google Cloud + un compte de service, authentification plus lourde à mettre en place qu'un simple abonnement API (Planetary Computer n'en demandait aucune). |

## Contrainte technique rencontrée : Windows Smart App Control

Cette machine a le **Contrôle intelligent des applications (Smart App Control)** activé
(`VerifiedAndReputablePolicyState=1` dans le registre Windows — confirmé via
`Get-ItemProperty HKLM:\SYSTEM\CurrentControlSet\Control\CI\Policy`). Cette protection,
une fois activée, ne peut être désactivée que par une réinstallation complète de Windows :
on n'a donc **pas touché** à ce réglage, qui relève d'une décision de sécurité du
propriétaire de la machine, pas du projet.

Cette protection bloque le chargement de bibliothèques Python compilées (fichiers `.pyd`)
qu'elle juge insuffisamment "réputées" aux yeux de Microsoft, même téléchargées depuis PyPI,
la source officielle. Diagnostic confirmé via le journal d'évènements Windows
`Microsoft-Windows-CodeIntegrity/Operational` (évènement 3077) :

```
Code Integrity determined that a process (...python.exe) attempted to load
...pydantic_core.cp310-win_amd64.pyd that did not meet the Enterprise signing
level requirements or violated code integrity policy.
```

Deux bibliothèques du projet étaient concernées dans leur toute dernière version :
- `pydantic-core` (dépendance de Pandera et de MLflow) — version bloquée : 2.50.4.
- `rasterio` (dépendance de la collecte NDVI réelle) — version bloquée : 1.4.4.

**Solution appliquée :** épingler des versions un peu plus anciennes et largement diffusées
de ces mêmes bibliothèques, qui passent le contrôle de réputation sans aucun problème et
restent pleinement compatibles avec le reste de l'environnement (vérifié par import réel de
chaque paquet, pas supposé) :
- `pydantic==2.6.4` / `pydantic_core==2.16.3`
- `rasterio==1.3.11` (compatible numpy 2.x, contrairement à des versions encore plus
  anciennes comme 1.3.9 qui échouent avec `numpy.core.multiarray failed to import`)

Ces versions sont figées dans `requirements.txt` avec ce commentaire explicatif, pour que
quiconque re-déploie ce projet sur une machine similaire comprenne immédiatement pourquoi
ces pins existent plutôt que de re-découvrir le problème à froid.

**Deuxième manifestation du même blocage, rencontrée à l'étape 8 (orchestration) :** les
scripts `.exe` auto-générés par `pip` pour les commandes en ligne de commande (`dvc.exe`,
potentiellement `pytest.exe`/`ruff.exe`) sont eux aussi bloqués par Smart App Control (même
diagnostic : stub non signé, pas encore réputé). Conséquence pratique : **ce projet
n'invoque jamais ces commandes directement** (`dvc ...`, `pytest ...`) mais toujours via
`python -m dvc ...` / `python -m pytest ...` — `python.exe` lui-même passe sans problème
Smart App Control (il est utilisé depuis le début), donc cette forme d'invocation contourne
le blocage sans désactiver aucune protection. C'est pour cette raison que `Makefile`
(`make pipeline`) et `dvc.yaml` (chaque `cmd:` de stage) utilisent systématiquement la forme
`python -m <module>`, jamais le nom de commande nu.

## Contrainte rencontrée : l'activation de l'API Earth Engine ne suffit pas

Lors de la mise en place de la collecte NDVI réelle, activer l'API "Google Earth Engine API"
dans la console Google Cloud (étape documentée par la plupart des tutoriels) **n'a pas suffi**.
Deux étapes supplémentaires, non évidentes, ont été nécessaires pour obtenir un accès
fonctionnel, découvertes directement via les messages d'erreur retournés par l'API (pas
supposées à l'avance) :

1. **Enregistrer le projet Google Cloud lui-même pour Earth Engine** (pas seulement activer
   l'API) via `https://console.cloud.google.com/earth-engine/configuration?project=<ID>` —
   sans cette étape, l'erreur est explicite : `"Project <ID> is not registered to use Earth
   Engine."`.
2. **Accorder au compte de service le rôle IAM "Éditeur de ressources Earth Engine (bêta)"**
   (`roles/earthengine.writer`) — sans ce rôle, l'enregistrement du projet seul ne suffit pas :
   l'erreur devient `"Permission 'earthengine.computations.create' denied on resource
   'projects/<ID>'"`, qui pointe précisément vers le rôle IAM manquant plutôt que vers un
   problème d'identifiants.

Ces deux étapes ont été ajoutées explicitement à la procédure documentée dans `README.md`, pour
qu'un tiers redéployant ce projet ne perde pas de temps à re-découvrir ces deux messages
d'erreur à froid.
