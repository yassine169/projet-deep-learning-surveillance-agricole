# Plan de démonstration orale (5-10 minutes)

Objectif : montrer que le pipeline tourne réellement, qu'un échec de qualité arrête vraiment
le traitement, et présenter l'architecture de fusion — sans réciter le rapport.

## Avant la démo (préparation, pas devant le jury)

```bash
cd "Deep_learning project"
.venv/Scripts/activate     # ou : source .venv/Scripts/activate (Git Bash)
dvc status                 # doit afficher "Data and pipelines are up to date"
```

## 1. Exécution du pipeline (≈2 min)

**À dire** : "Notre pipeline Tâche 2 était un notebook unique, non testé, non reproductible.
On l'a transformé en pipeline DataOps : une seule commande le reconstruit entièrement."

```bash
make pipeline
```

- Montrer que les 8 étapes s'exécutent dans l'ordre (ingestion → validation → nettoyage →
  alignement → découpage → tests).
- Relancer immédiatement la même commande : **"Data and pipelines are up to date"** — montre
  l'idempotence réelle.
- Changer un paramètre dans `configs/params.yaml` (ex. `split.val_years`) et relancer :
  montrer que **seules** les étapes `split` et `test` se rejouent (affiché à l'écran),
  prouvant le caractère incrémental.

## 2. Échec contrôlé d'un test de qualité (≈2 min)

**À dire** : "Le pipeline doit s'arrêter si les données deviennent invalides. On le démontre
sans toucher aux vraies données : une copie en mémoire est corrompue, pas le fichier réel."

```bash
.venv/Scripts/python scripts/demo_echec_controle.py
```

- Montrer le message d'injection, puis l'échec Pandera détaillé (colonne, règle violée,
  valeur fautive).
- Rappeler : *"les données réelles sur data/raw/ n'ont pas été touchées"* (vérifiable par
  `git status` ou en relançant `dvc status` ensuite, qui reste propre).
- (Optionnel si le temps le permet) `DEMO_BREAK_PANDERA_TEST=1 .venv/Scripts/python -m pytest
  tests/test_demo_volontairement_cassable.py -v` pour montrer un vrai test pytest qui échoue.

## 3. Présentation de l'architecture de fusion (≈3-4 min)

**À dire** : "Plutôt qu'une recommandation générique, on a mesuré nos données pour justifier
le choix de fusion."

- Montrer le tableau `docs/partie_B_fusion.md` §B.2.2 : la culture explique 85.7% de la
  variance du rendement, mais en regardant les corrélations **à l'intérieur de chaque
  culture**, la météo redevient fortement corrélée — avec un signe qui change selon la
  culture (paradoxe de Simpson). *"C'est un chiffre qu'on a calculé sur nos vraies données,
  pas une affirmation générale du cours."*
- Montrer le schéma `docs/figures/architecture_fusion.png` : embeddings crop/country, modulation
  FiLM, porte GMU.
- Lancer le prototype réel :
  ```bash
  .venv/Scripts/python -m src.fusion.fusion_module
  ```
  Montrer la sortie : passe avant réelle sur un batch de 32 lignes, forme `(32,)`, aucun NaN.

## 4. Questions anticipées et réponses courtes

| Question probable | Réponse courte |
|---|---|
| "Le NDVI est-il réel ?" | Non, simulé par défaut — mais la collecte réelle (Sentinel-2 via Planetary Computer) est implémentée et testée (NDVI=0.406 obtenu pour la France, 2022) ; inutilisable sur nos années 2008-2013 car Sentinel-2 n'existe que depuis 2015. |
| "Pourquoi pas d'attention croisée ?" | 943 lignes d'entraînement seulement — un Transformer sur-apprendrait ; pas de séquence/image réelle à exploiter actuellement. |
| "Le modèle est-il entraîné ?" | Non, seule la passe avant est prototypée (bonus B.4) ; l'entraînement réel est prévu Tâche 4, stages déjà esquissés dans `dvc.yaml`. |
| "Pourquoi DVC et pas Git LFS ?" | Déconseillé par l'énoncé pour les gros volumes ; DVC permet un remote local gratuit, sans compte cloud. |

## Commandes de secours si quelque chose ne fonctionne pas en direct

- `make test` → doit afficher `31 passed`.
- `make lint` → doit afficher `All checks passed!`.
- Rapport qualité déjà généré : ouvrir `reports/quality_report.html` dans un navigateur.
- Dashboard déjà testé : `make dashboard` (Ctrl+C pour arrêter).
