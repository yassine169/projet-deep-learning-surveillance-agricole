VENV_PY := .venv/Scripts/python.exe

.PHONY: pipeline test lint quality-report drift docker-build docker-run dashboard

## Commande unique demandee par l'enonce (Tache 3, section "Ce qui est attendu") :
## reconstruit les donnees preparees a partir des sources, avec controles qualite.
pipeline:
	$(VENV_PY) -m dvc repro

test:
	$(VENV_PY) -m pytest -v

lint:
	$(VENV_PY) -m ruff check src tests scripts

quality-report:
	$(VENV_PY) scripts/build_quality_report.py

drift:
	$(VENV_PY) scripts/detect_drift.py

docker-build:
	docker build -t projet7-pipeline .

docker-run:
	docker run --rm projet7-pipeline

dashboard:
	$(VENV_PY) -m streamlit run app/dashboard.py
