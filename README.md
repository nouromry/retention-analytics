# Customer Revenue & Retention Analytics

**What should an e-commerce business do when almost no customer comes back?** An end-to-end
analytics project on 100,000 real orders from Olist, a Brazilian marketplace. It covers the
raw files, a tested dbt warehouse, statistics, models and causal estimates, decisions with
their uncertainty, a dashboard, and an AI analyst that answers questions in SQL.

[![CI](https://github.com/nouromry/retention-analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/nouromry/retention-analytics/actions/workflows/ci.yml)
![Python 3.12 | 3.13](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
![Data: CC BY-NC-SA 4.0](https://img.shields.io/badge/data-CC%20BY--NC--SA%204.0-lightgrey)

**[Live dashboard](https://retention-analytics.streamlit.app)** ·
[Findings](#methods-and-honesty) · [Phase-by-phase details](docs/phases.md) ·
[Changelog](CHANGELOG.md)

## The answer in 30 seconds

1. **Only 2% of customers buy again within 6 months** (3.1% within a year). Repeat customers
   bring 4.1% of revenue: growth has to come from first purchases, not from loyalty.
2. **Late delivery hurts reviews, but it does not clearly stop people coming back.** A late first
   delivery causes a review 1.9 points lower (out of 5). This holds after adjusting for
   everything known at checkout, and it is robust to hidden factors (E-value 7.4). Its effect on
   returning (-0.35 points, 95% CI -0.97 to +0.35) can't be told apart from zero.
3. **Acquisition is worth about 20 times retention as a revenue lever.** 10% more new customers
   adds about R$ 1.17M a year. Raising the return rate by half a point adds R$ 54k.
4. **Test a cheaper coupon, not the planned one.** The planned 10% second-purchase coupon needs a
   +177% uplift to break even, which no plausible result reaches: don't launch it, and don't
   test it. A 5% coupon sent by e-mail (break-even +33%) is worth testing. Detecting a +30%
   uplift needs about 9,900 new customers per arm, roughly 9 months including the 180-day wait.
   Read the result once at the end: checking it every week would raise false positives from 5%
   to 20%.
5. **The AI analyst answers 97% of answerable test questions correctly** (29/30 by result set, 6/7
   on questions held out from tuning). It refused all 10 out-of-scope and adversarial questions.

## Architecture

```mermaid
flowchart LR
    csv[("Kaggle: Olist<br/>9 CSV files")] --> raw

    subgraph dagster["Dagster: 49 assets, schedule, sensor, failure log"]
        direction LR
        raw["raw<br/>DuckDB, text as loaded"] --> stg["dbt staging<br/>types, cleaning"]
        stg --> int["dbt intermediate<br/>one row per order"]
        int --> marts["dbt marts<br/>star schema, metrics,<br/>cohorts, RFM"]
        marts --> ana["analysis<br/>Kaplan-Meier, RFM"]
        marts --> mod["models<br/>CLV, return propensity"]
        mod --> dec["decisions<br/>causal effects, levers,<br/>experiments"]
        ana --> exp["app export<br/>25 small Parquet files"]
        dec --> exp
        exp --> cat["AI catalog"]
        dq{{"198 dbt tests<br/>data-quality report"}} -.-> stg
        dq -.-> int
        dq -.-> marts
    end

    exp --> app["Streamlit dashboard"]
    cat --> ai["AI analyst<br/>question to SQL"]
    exp --> ai
    ai --> app
```

The dashboard reads only the committed Parquet files, so it runs anywhere with
`requirements-app.txt` alone. The Dagster asset graph itself is in
[docs/img/asset_graph.png](docs/img/asset_graph.png).

## Screenshots

| Home | Growth levers (what-if) |
|---|---|
| ![Home page](docs/img/app_home.png) | ![Growth levers: what-if on 12-month revenue](docs/img/app_levers.png) |
| **Delivery & reviews** | **Ask the data (AI analyst)** |
| ![Delivery and reviews: raw difference vs causal estimate](docs/img/app_delivery.png) | ![Ask the data: an answer with its table and SQL](docs/img/app_ask.png) |

## Tech stack

| Layer | Tool | Why |
|---|---|---|
| Storage and SQL | DuckDB | An analytical database in one file: no server, fast on a million rows |
| Transformation | dbt (dbt-duckdb) | SQL models with tests, documentation and lineage; 198 data tests |
| Orchestration | Dagster | One asset graph from CSV to dashboard, with the dbt tests as checks |
| Statistics | lifelines, SciPy | Kaplan-Meier for censored time to second purchase, tests with corrections |
| Models | pymc-marketing, scikit-learn, LightGBM, SHAP | BG/NBD and Gamma-Gamma lifetime value; return propensity with explanations |
| Causal inference | scikit-learn (IPW, AIPW) | Doubly robust effects, with overlap and balance checks and E-values |
| Dashboard | Streamlit, Plotly | Pages for a non-analyst, built on aggregated files only |
| AI analyst | Groq (`gpt-oss-120b`) or Ollama, sqlglot, DuckDB | Text to SQL on a generated catalog, with a validator and a locked engine |
| Quality | pytest, ruff, sqlfluff, GitHub Actions | Tests run offline on fake data with planted problems |
| Packaging | Docker, Docker Compose | The dashboard alone, or the whole pipeline |

## Quick start

**1. View it online:** [the live dashboard](https://retention-analytics.streamlit.app).

**2. Run the dashboard only** (no data download, no warehouse):

```bash
pip install -r requirements-app.txt && streamlit run app/Home.py   # http://localhost:8501
# or
docker compose up app
```

To ask the AI analyst your own questions, add a free Groq key, either as
`GROQ_API_KEY=...` in `.env` (Docker, see [.env.example](.env.example)) or as
`GROQ_API_KEY = "..."` in `.streamlit/secrets.toml`. Both files are gitignored. Without a key,
the page shows recorded answers.

**3. Run the full pipeline** (raw CSVs to dashboard, about 10 minutes):

First put the 9 Olist CSVs in `data/raw_csv/`. You can download the zip from
[Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) and unzip it there. Or run
`python -m pipelines.download` with a Kaggle API token in `~/.kaggle/kaggle.json` (kaggle.com →
Settings → API → *Create New Token*).

```bash
# with a virtual environment (Python 3.12 or 3.13)
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
export DAGSTER_HOME="$PWD/.dagster_home"                 # PowerShell: $env:DAGSTER_HOME="$PWD\.dagster_home"
dbt parse --project-dir dbt --profiles-dir dbt
dagster job execute -m orchestration.definitions -j full_pipeline_job
python -m pytest -q                                     # the tests need no download
dagster dev                                             # optional: the UI on http://localhost:3000

# or with Docker (data/raw_csv is mounted into the containers)
docker compose --profile pipeline run --rm pipeline     # the full pipeline, once
docker compose up dagster                               # the UI on http://localhost:3000
```

The pipeline writes `data/warehouse.duckdb`, the fitted models in `artifacts/`, the reports in
`docs/` and the dashboard's files in `app/data/`. Every step can also be run on its own: see
[docs/phases.md](docs/phases.md).

## Project structure

```
pipelines/      download, raw load, raw profile, data-quality report
dbt/            staging → intermediate → marts, seeds, tests, macros
orchestration/  Dagster assets, jobs, schedule, sensor
analysis/       retention, CLV, propensity, causal effects, levers, experiments, app export
config/         model settings and campaign assumptions (models.yml)
app/            Streamlit dashboard; app/data/ holds the aggregated Parquet files it reads
ai_analyst/     agent, SQL validator, catalog, prompts, providers, eval/ (golden set)
notebooks/      the story of each analysis phase
docs/           findings, model and AI cards, data-quality report, phases, images
tests/          fake Olist files with planted problems, and the tests
```

## Methods and honesty

The choices that make the numbers trustworthy, and where each one is written up:

- **A purchase is a customer-day.** Olist splits one checkout into several orders, and coming
  back the same day isn't retention. People are counted by `customer_unique_id`, and the
  analysis window covers only complete months (January 2017 to July 2018). See the
  [definitions and cleaning decisions](docs/phases.md#phase-2-dbt-models).
- **Censoring is handled, not ignored.** Time to second purchase uses Kaplan-Meier, so a recent
  customer counts only for the time we could watch them. Five first-purchase factors are tested
  with a Bonferroni correction. See [findings_retention.md](docs/findings_retention.md).
- **Models are judged on the future, not on a random split.** The lifetime-value model is fitted
  on purchases up to January 2018 and checked on February to July, against a naive forecast. The
  return model uses a time-based split and reports lift with confidence intervals. See
  [findings_models.md](docs/findings_models.md) and the [model card](docs/model_card.md).
- **Causal claims are made only with checks.** Effects are estimated with IPW and doubly robust
  AIPW on what is known at checkout, after overlap and balance checks. E-values say how strong
  a hidden factor would have to be to explain an effect away. See
  [findings_decisions.md](docs/findings_decisions.md).
- **Experiments are sized before they are run.** The test is sized with a power analysis that
  includes the 180-day wait. A simulation of 4,000 A/A tests shows the cost of peeking. The value
  of information decides whether a test is worth running at all. See the
  [experiment brief](docs/experiment_template.md).
- **The data is tested every time it is built.** 198 dbt tests cover keys, links, values,
  volumes and business rules. Known source issues have limits that turn a warning into an error.
  See [data_quality.md](docs/data_quality.md).
- **The AI analyst is evaluated like a model.** It is scored on 40 golden questions by result
  set, not SQL text, with 10 held out and never tuned on. Every failure is published in
  [ai_analyst_eval.md](docs/ai_analyst_eval.md), and its limits are in the
  [AI analyst card](docs/ai_analyst_card.md).

## Limits

- **Observational data from one marketplace, 2016 to 2018.** The causal estimates assume that
  nothing important is unmeasured, and the E-values say how fragile that is.
- **There is no cost or marketing data.** Margins, coupon costs and lever sizes are stated
  assumptions in [config/models.yml](config/models.yml).
- **The models are weak.** With 2% returning, who comes back is close to unpredictable from the
  first purchase (ROC-AUC 0.56). The model card says what the models are and aren't for.
- **The AI analyst can be wrong.** Check its SQL before quoting a number. The hosted version shares
  a small free quota, so live questions are limited.

## Data, licence and author

- **Data:** the [Olist Brazilian E-Commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce),
  released by Olist under CC BY-NC-SA 4.0. Raw data and the warehouse are not in this repository.
  The small aggregates in `app/data/` are derived from the dataset and keep its licence.
- **Code:** MIT, see [LICENSE](LICENSE).
- **Author:** Nour Omri, [github.com/nouromry](https://github.com/nouromry).
