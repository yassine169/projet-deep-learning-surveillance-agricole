VENV_PY := .venv/Scripts/python.exe

.PHONY: pipeline test lint quality-report drift docker-build docker-run dashboard

pipeline:
	$(VENV_PY) -m dvc repro

test:
	$(VENV_PY) -m pytest -v

lint:
	$(VENV_PY) -m ruff check src tests scripts

quality-report:
	$(VENV_PY) scripts/build_quality_report.py

drift:
	$(VENV_PY) scripts/detect_drift.py --before data/processed/train.csv --after data/processed/test.csv

docker-build:
	docker build -t projet7-pipeline .

docker-run:
	docker run --rm projet7-pipeline

dashboard:
	$(VENV_PY) -m streamlit run app/dashboard.py

mlflow-demo:
	$(VENV_PY) scripts/mlflow_demo.py

report:
	$(VENV_PY) scripts/build_report_pdf.py --source rapport.md --label "Tache 3"

report-tache4:
	$(VENV_PY) scripts/build_report_pdf.py --source rapport_tache4.md --label "Tache 4"

mlflow-ui:
	$(VENV_PY) -m mlflow ui --backend-store-uri sqlite:///mlflow.db
