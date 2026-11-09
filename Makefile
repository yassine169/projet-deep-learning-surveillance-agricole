VENV_PY := .venv/Scripts/python.exe

.PHONY: pipeline test lint quality-report drift docker-build docker-run dashboard

pipeline:
	. .venv/Scripts/activate 2>/dev/null || . .venv/bin/activate; python -m dvc repro

test:
	$(VENV_PY) -m pytest -v

lint:
	$(VENV_PY) -m ruff check src tests scripts

quality-report:
	$(VENV_PY) scripts/build_quality_report.py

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
