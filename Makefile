VENV_PY := .venv/Scripts/python.exe
MLFLOW_UI_VENV_PY := .venv-mlflow-ui/Scripts/python.exe

.PHONY: pipeline test lint quality-report drift docker-build docker-run dashboard mlflow-ui-setup optimize robustness explain model-select report-tache5 docker-prepare-db docker-up docker-down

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

docker-prepare-db:
	$(VENV_PY) scripts/prepare_docker_mlflow_db.py

docker-up: docker-prepare-db
	docker compose up --build

docker-down:
	docker compose down

dashboard:
	$(VENV_PY) -m streamlit run app/dashboard.py

mlflow-demo:
	$(VENV_PY) scripts/mlflow_demo.py

report:
	$(VENV_PY) scripts/build_report_pdf.py --source rapport.md --label "Tache 3"

report-tache4:
	$(VENV_PY) scripts/build_report_pdf.py --source rapport_tache4.md --label "Tache 4"

report-tache5:
	$(VENV_PY) scripts/build_report_pdf.py --source rapport_tache5.md --label "Tache 5"

optimize:
	$(VENV_PY) -m src.optimization.optimize

robustness:
	$(VENV_PY) -m src.robustness_eval
	$(VENV_PY) -m src.robustness_distribution_shift

explain:
	$(VENV_PY) -m src.explainability

model-select:
	$(VENV_PY) -m src.model_selection

mlflow-ui-setup:
	python -m venv .venv-mlflow-ui
	$(MLFLOW_UI_VENV_PY) -m pip install -r requirements-mlflow-ui.txt

mlflow-ui:
	$(MLFLOW_UI_VENV_PY) -m mlflow ui --backend-store-uri sqlite:///mlflow.db
