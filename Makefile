DBT_DIRS = --project-dir dbt --profiles-dir dbt

.PHONY: install data load profile transform dq dbt-docs app test lint all docker-app docker-pipeline

install:
	pip install -e ".[dev]"

data:
	python -m pipelines.download

load:
	python -m pipelines.load_raw

profile:
	python -m pipelines.profile_raw

transform:
	dbt build $(DBT_DIRS)

# Clean first: if dbt can't even start, the report must not read the results of an older run.
# The "-" lets the report run when a test fails; the report then stops make itself.
dq:
	dbt clean $(DBT_DIRS)
	-dbt build $(DBT_DIRS)
	python -m pipelines.dq_report

dbt-docs:
	dbt docs generate $(DBT_DIRS)
	dbt docs serve $(DBT_DIRS)

# The dashboard reads app/data/*.parquet (written by the app_export asset).
app:
	streamlit run app/Home.py

test:
	python -m pytest -q

lint:
	ruff check .
	sqlfluff lint dbt/models dbt/tests

all: data load profile dq

# Docker: the dashboard alone, or the whole pipeline once (the CSVs in data/raw_csv)
docker-app:
	docker compose up app

docker-pipeline:
	docker compose --profile pipeline run --rm pipeline
