# Changelog

One entry per phase of the project. Versions before 1.0.0 were not tagged; their commits are
named after the phase. The details of each phase are in [docs/phases.md](docs/phases.md).

## v1.0.0 (2026-12-14)

The finished project.

- README rewritten for a first read: the findings in 30 seconds, one architecture diagram,
  quick start in three options, methods and limits. The phase-by-phase details moved to
  [docs/phases.md](docs/phases.md).
- MIT licence for the code; the data keeps its CC BY-NC-SA 4.0 licence.
- A test that fails on any broken relative link or image in the README and `docs/`.
- Leftovers removed. The `wrapt<2.6` cap stays: without it, pip still picks the
  development release `wrapt 2.6.0.dev1`.
- Checked from a fresh clone: venv, install, Kaggle CSVs, full pipeline, tests, dashboard.
- Reproducible outputs. The fresh clone first produced slightly different intervals, because
  ties were broken arbitrarily: which of two equal first-day orders gave the payment type and
  address, unordered rows before seeded sampling, SHAP's unseeded layout, and the AI catalog's
  example values. With the ties fixed, a fresh clone and this machine generate the same
  reports, charts and catalog; Parquet values agree to floating-point precision.

## v0.9 (2026-12-14): Protect the hosted AI analyst, Docker

- AI analyst on a small free quota:
  - 5 questions per session in hosted mode (`RA_MAX_QUESTIONS`);
  - the 6 example questions are answered from answers recorded and checked by the evaluation,
    with no model call, and the `ai_catalog` asset re-runs their SQL after every export;
  - identical questions are answered from a shared cache for a day;
  - when the quota is used up, the page shows the example answers and a plain message, not an
    error.
- `Dockerfile.app` (the dashboard on the committed Parquet files) and `Dockerfile.pipeline`
  (dbt, Dagster, models); `docker-compose.yml` with `app`, `dagster` and a one-off `pipeline`.
- CI builds the dashboard image and checks that it serves.

## v0.8 (2026-12-14): AI analyst

- "Ask the data": questions in plain English answered with one DuckDB `SELECT` on documented
  tables, with the SQL, a table, a chart and a caveat. Groq by default, Ollama locally.
- A semantic catalog generated from dbt's manifest and the app data's documentation (Dagster
  asset `ai_catalog`).
- Guardrails:
  - an injection pre-filter;
  - a sqlglot validator (one read-only SELECT on allowlisted tables);
  - a DuckDB connection locked against file access;
  - a timeout, at most 2 retries, no identifiers shown, no prompt or key leaks.
- A 40-question golden set with 10 held-out questions. Execution accuracy is 29/30 (97%), and
  every injection was blocked.

## v0.7 (2026-12-14): Dashboard

- An eight-page Streamlit dashboard on aggregated Parquet files in `app/data/`, written by the
  Dagster asset `app_export`. It runs without the raw data, the warehouse or the models.
- A what-if page on revenue levers and an experiment planner that call the analysis code.
- Every page is tested headless; an app-only CI job installs `requirements-app.txt` alone.

## v0.6 (2026-12-10): Decisions

- The causal effect of a late first delivery, with IPW and doubly robust AIPW, overlap and
  balance checks, and E-values:
  - reviews: -1.91 points;
  - returning: not distinguishable from zero.
- A revenue lever model: more new customers is worth about 20 times the retention lever.
- An experiment toolkit:
  - sample size and duration;
  - a simulation of the cost of peeking;
  - the value of information of three coupon designs;
  - an experiment brief template.

## v0.5 (2026-12-06 and 2026-12-10): Retention, lifetime value, return propensity

- 5a: cohort retention, Kaplan-Meier time to second purchase by first-purchase factors (with
  multiple-testing correction), and RFM segments as dbt marts.
- 5b: lifetime value with BG/NBD and Gamma-Gamma, checked on a holdout period.
- 5b: a 180-day return model (logistic regression and LightGBM, time-based split) with a model
  card, SHAP values and a campaign break-even simulation.

## v0.4 (2026-12-06): Orchestration

- The whole pipeline as Dagster assets, with the dbt tests as asset checks.
- One warehouse writer at a time (a concurrency pool).
- A daily schedule, a sensor on changed CSV files, and a failure log.

## v0.3 (2026-12-02): Data quality

- 198 dbt tests: keys, links, values, volumes, business rules, and known issues with limits.
- A data-quality report, and CI that builds dbt on fake data with planted problems.

## v0.2 (2026-12-02): dbt models

- Staging, intermediate and marts (a star schema plus monthly metrics) in DuckDB.
- Written definitions of customer, purchase, revenue, late delivery and the analysis window.
- 17 cleaning decisions, each measured on the raw data.

## v0.1 (2026-12-02): Raw layer

- The 9 Olist CSVs loaded untouched (all text) into DuckDB, with header checks, a load log and
  lineage columns.
- A profile of the raw data.
