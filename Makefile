VENV_PY := .venv/Scripts/python.exe

.PHONY: pipeline test lint quality-report drift docker-build docker-run dashboard

## Commande unique demandee par l'enonce (Tache 3, section "Ce qui est attendu") :
## reconstruit les donnees preparees a partir des sources, avec controles qualite.
## dvc.yaml appelle "python" nu (pas un chemin Windows/Linux fige) pour rester
## portable entre cette machine et la CI (Ubuntu) : on active donc le venv
## avant d'appeler dvc repro. On invoque "python -m dvc" (pas le script
## dvc.exe genere par pip) car Windows Smart App Control, actif sur cette
## machine, bloque l'execution de ce stub .exe pip - voir
## docs/justification_outils.md. python.exe lui-meme n'est pas concerne.
pipeline:
	. .venv/Scripts/activate 2>/dev/null || . .venv/bin/activate; python -m dvc repro

test:
	$(VENV_PY) -m pytest -v

lint:
	$(VENV_PY) -m ruff check src tests scripts

quality-report:
	$(VENV_PY) scripts/build_quality_report.py

## Exemple concret : derive du NDVI entre le notebook Tache 2 original
## (bug "cle USA perdue" non corrige) et le pipeline actuel.
drift:
	$(VENV_PY) scripts/detect_drift.py --before "git:a724699:data_clean/dataset_final_projet7.csv" --after data/interim/merged.csv

docker-build:
	docker build -t projet7-pipeline .

docker-run:
	docker run --rm projet7-pipeline

dashboard:
	$(VENV_PY) -m streamlit run app/dashboard.py

mlflow-demo:
	$(VENV_PY) scripts/mlflow_demo.py

report:
	$(VENV_PY) scripts/build_report_pdf.py
