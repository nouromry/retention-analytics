# Customer Revenue & Retention Analytics

An end-to-end analytics platform on the [Olist Brazilian e-commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
(~100K real orders, 9 linked tables) that answers the questions every customer business asks:

1. **Who are our customers** and how do they segment?
2. **Who stops buying, and why?** (retention cohorts, churn drivers)
3. **What is each customer worth?** (customer lifetime value)
4. **What will next quarter look like?** (revenue forecast)
5. **What should we change?** (what-if simulations, A/B test analysis)

## Status

| Phase | What | Status |
|---|---|---|
| 1 | Raw ingestion into DuckDB + data profiling | ✅ done |
| 2 | dbt models (staging → star schema → metrics) | ✅ done |
| 3 | Data-quality tests in CI | ✅ done |
| 4 | Orchestration with Dagster | ✅ done |
| 5a | Retention: cohorts, time to second purchase, RFM segments | ✅ done |
| 5b | Customer lifetime value, return-propensity model, campaign simulation | ✅ done |
| 6 | Decisions: causal effect of late delivery, revenue levers, experiment toolkit | ✅ done |
| 7 | Streamlit dashboard | ✅ done |
| 8 | AI analyst (questions → SQL on documented marts) | ✅ done |
| 9 | Docker, deployment, write-up | ⏳ |

## Quick start

Needs Python 3.12 or 3.13 (`pymc-marketing` needs 3.12+, `dagster-dbt` does not support 3.14 yet).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

python -m pipelines.download       # Olist CSVs -> data/raw_csv/
python -m pipelines.load_raw       # CSVs -> data/warehouse.duckdb, schema raw
python -m pipelines.profile_raw    # -> docs/raw_profile.md
dbt build --project-dir dbt --profiles-dir dbt   # models + data tests, run from the root
python -m pipelines.dq_report      # -> docs/data_quality.md
python -m analysis.report          # retention charts + docs/findings_retention.md
python -m analysis.models_report   # CLV, propensity -> artifacts/, docs/findings_models.md
python -m analysis.decisions_report  # causal effects, levers, experiments -> docs/findings_decisions.md
python -m analysis.app_export      # aggregated Parquet files for the dashboard -> app/data/
python -m ai_analyst.catalog       # the AI analyst's catalog -> ai_analyst/catalog.json
streamlit run app/Home.py          # the dashboard, see [Dashboard](#dashboard)
python -m ai_analyst.eval          # AI analyst evaluation on Groq (needs GROQ_API_KEY)
python -m pytest -q                # tests (no download needed)
```

Or run all of it from the Dagster UI, see [Orchestration](#orchestration).

With `make`: `make install all test`. `make dq` runs the dbt build and the
data-quality report, `make dbt-docs` opens the documentation of every model, `make app` starts
the dashboard.

**Kaggle login:** if the download asks for credentials, create a token at
kaggle.com → Settings → API → *Create New Token*, and save `kaggle.json` in `~/.kaggle/`
(Windows: `C:\Users\<you>\.kaggle\`). Or download the zip from the Kaggle page and unzip
the 9 CSVs into `data/raw_csv/`.

## Phase 1: raw layer

```
data/raw_csv/*.csv  ──►  pipelines/load_raw.py  ──►  warehouse.duckdb
                         · header check                 raw.customers, raw.orders, ...
                         · all columns VARCHAR          raw._load_log
                         · lineage columns
                         · one transaction per file
```

Design choices:

- **Raw means untouched.** Every column is stored as text; types, renames and cleaning
  happen in dbt staging. This keeps zip prefixes like `01037` intact and means a bad value
  never stops a load.
- **Fail early.** Each file's header is compared with the schema in `pipelines/config.py`
  before anything is written. A renamed or missing column stops the run with a clear error.
- **Idempotent and traceable.** Re-running replaces the tables; every load is recorded in
  `raw._load_log` with the file's SHA-256 and row count, and every row carries
  `_source_file` and `_loaded_at`.

Profiling (`notebooks/01_raw_profiling.ipynb`, `docs/raw_profile.md`) measures missing
values, duplicate keys, broken links between tables, impossible dates and first business
signals (repeat rate, late deliveries vs review scores). Each finding becomes a cleaning
rule or a test in the next phases.

## Phase 2: dbt models

```
raw            staging (views)        intermediate (views)        marts (tables)
9 tables  ──►  stg_* (9 models)  ──►  int_order_items_agg    ──►  fct_orders       fct_order_items
all text       · types                int_order_payments_agg      dim_customers    dim_products
               · clean text, zips     int_order_reviews           dim_sellers      dim_date
               · one row per key      int_zip_geolocation                │
                                      int_orders_enriched                ▼
                                      int_customer_orders         metrics_monthly
```

- **Staging** fixes types and formats, one model per raw table.
- **Intermediate** brings everything to one row per order. The business rules (what is a
  revenue order, what is late) are written once, in `int_orders_enriched`.
- **Marts** are the star schema that the next phases query. Every key is tested for
  uniqueness and missing values, and the links between facts and dimensions are tested too.

### Definitions

| Term | Meaning |
|---|---|
| Customer | One `customer_unique_id`. Olist creates a new `customer_id` for every order, so it can't be used to count people. |
| Revenue order | The status is not `canceled` or `unavailable`, and the order has at least one item. |
| Revenue | Item prices + freight of revenue orders (`order_value`), in BRL. What was paid is kept separately as `payment_value`. |
| Purchase | One customer on one **calendar day**, whatever the number of revenue orders. Olist can split one checkout into several orders, and coming back the same day isn't retention. |
| Cohort | The month of a customer's first purchase, over the whole history. |
| Repeat customer | Purchases on more than one day (`n_purchases > 1`). |
| Order-level repeat rate | Secondary figure: customers with more than one revenue order (`n_orders > 1`), split checkouts included. It is higher, and it is close to what `docs/raw_profile.md` reports. |
| New / returning customer | In a month: the customer's first purchase is in it / a later purchase is in it. Someone can be both in the same month. |
| Late delivery | Delivered on a later **calendar day** than promised. Measured only on delivered orders with usable dates. |
| Analysis window | 2017-01-01 to 2018-07-31, the 19 months with complete data. Orders outside it stay in the marts with `is_in_analysis_window = false`. |

The window, the non-revenue statuses and the bounding box of Brazil are variables in
`dbt/dbt_project.yml`.

### Cleaning decisions

| Problem in the raw data | Size | What the models do |
|---|---|---|
| Incomplete months at both ends | 329 orders from 2016-09 to 2016-12 (none in November); August 2018 fades from 256 orders on the 20th to 1 on the 31st; 20 orders after that, 19 of them canceled and none delivered | Analysis window 2017-01 to 2018-07; 92,580 of 99,441 orders are inside. The others stay in the tables |
| One checkout split into several orders | 283 revenue orders have exactly the same time as the customer's previous one; 930 are on the same day | Retention counts purchase days, not orders |
| `customer_id` changes with every order | 99,441 ids for 96,096 people | All customer metrics use `customer_unique_id` |
| One `review_id` on several orders | 789 ids, 1,603 rows | The key is `review_id` + `order_id`, so every order keeps its review |
| Several reviews for one order | 547 orders | `int_order_reviews` keeps the latest answered |
| Orders without items | 775 (603 unavailable, 164 canceled, 8 other) | Kept in `fct_orders`, but not revenue orders |
| Canceled or unavailable orders that do have items | 467 orders, R$ 108,026 | Not counted as revenue |
| Status "delivered" without a delivery date | 8 orders | `has_date_issue = true`, delivery metrics are NULL |
| Delivered or approved before purchase | 0 orders | The same flag covers both if they ever appear (the fake test data has an order delivered before purchase) |
| The promised delivery date is stored as midnight | 1,292 orders arrived on the promised day, but after 00:00 | Compare calendar days: 6,534 late orders instead of 7,826 |
| Products without a category | 610 of 32,951 | Category `unknown` |
| Categories without an English name | 2 categories, 13 products | Use the Portuguese name, `has_translation = false` |
| Product weight of 0 g | 4 products | Treated as missing |
| Coordinates outside Brazil | 31 of 1,000,163 points | Dropped. The eastern limit is longitude -32, so the 11 points on the island of Fernando de Noronha stay |
| Cities written with and without accents | 73,437 geolocation rows | Accents removed, to match the customers file |
| Zip prefixes without a known position | 269 customers, 7 sellers | Kept, with NULL `lat` and `lng` |
| Payments that don't match the order value | 259 of 98,199 revenue orders differ by more than R$ 0.05 | Revenue comes from the items; `payment_value` is a separate column |

### Results for the analysis window

| Metric | Value |
|---|---|
| Revenue | R$ 14,686,733.23 (91,484 orders) |
| Customers | 88,494 |
| Repeat-customer rate (by purchase day) | **2.12%** (1,880 customers) |
| Order-level repeat rate | 3.04% (2,690 customers) |
| Late-delivery rate | 6.83% (6,138 of 89,852 delivered orders) |

Both repeat rates count what happened inside the window.

## Data quality

Every `dbt build` checks the data while it builds it: a model is only built when the tests of the
models before it have no errors. The last real run:

> **198 tests: 192 passed, 6 warnings, 0 failed, 0 skipped**

| Rule | Tests | Catches |
|---|---|---|
| Keys: `unique`, `not_null`, `not_empty_string` | 112 | Duplicates, missing ids, and amounts that could not be read as a number |
| Links: `relationships` | 9 | An order without its customer, an item without its product |
| Values: `non_negative`, `value_between`, `accepted_values` | 49 | Negative money, review scores outside 1-5, coordinates outside Brazil, a new status or payment type, rates outside 0-1 |
| Volume: `row_count_between` | 11 | A load that is cut short or doubled |
| Business rules: one SQL file each in `dbt/tests/` | 11 | Tables that disagree: monthly revenue vs orders, items vs orders, customers vs orders, cohorts, purchase numbers, delivery dates, cohort sizes, RFM coverage, a repeat rate that goes down, model features read from a later purchase |
| Known issues: `known_issue` | 6 | Imperfect source data getting worse |

The custom rules are in `dbt/macros/tests/`; no dbt package is used.

**Error or warning?**

- **Error**: the data can't be trusted. dbt reports a failure and doesn't update the models
  that depend on that data. This is the default.
- **Warning**: the source is imperfect, we know it, and the models handle it. Each of these rules
  has a limit, a share of the table's rows set above what the real data has today. Over the limit,
  the warning becomes an error.

| Known issue | Today | Error above |
|---|---|---|
| Products without a category | 610 (1.85%) | 3% |
| Products whose category has no English name | 13 (0.04%) | 0.2% |
| Customers without coordinates | 269 (0.28%) | 0.5% |
| Sellers without coordinates | 7 (0.23%) | 0.5% |
| Payments different from the order value | 259 (0.26%) | 0.5% |
| Orders with a date issue | 8 (0.008%) | 0.05% |

**Reading [docs/data_quality.md](docs/data_quality.md)** (written by `make dq` and by Dagster)

1. The summary line says if anything failed. "Skipped" tests did not run, because something before
   them failed.
2. "Needs attention" lists everything that did not pass, worst first, with the number of failing
   rows.
3. The last column there is a table with those rows, for example
   `select * from test_failures.known_issue_orders_with_date_issue`.
4. "All tests" has every rule, with its model and severity.

**In CI**, every push runs `ruff`, `sqlfluff`, a check of the Dagster project and `pytest`. There is no Kaggle data there: `pytest`
builds the dbt project on small fake files. It also breaks those files on purpose and checks that
the rules notice. Row counts and known-issue limits only make sense on the full data, so the normal
fixture build skips them (tag `real_data`).

## Orchestration

[Dagster](https://dagster.io) runs the whole pipeline as a graph of data assets: 49 assets, with
the 198 dbt tests as checks on them.

```
raw_csv_files ─► raw/* (9 tables) ─► staging/* ─► intermediate/* ─► marts/* ─┬─► data_quality_report ─┐
                       │      (dbt models, tests as asset checks)            ├─► retention_analysis ──┤
                       └─► raw_profile_report   seeds/* ─► marts/*           └─► models ─► decisions ─┴─► app_export ─► ai_catalog
```

![Asset graph in the Dagster UI](docs/img/asset_graph.png)

### Start the UI

`DAGSTER_HOME` is where Dagster keeps its settings and the history of runs. It has to be a full
path, and it has to be set in every new terminal:

```powershell
# Windows PowerShell, in the project folder
.venv\Scripts\activate
$env:DAGSTER_HOME = "$PWD\.dagster_home"
dagster dev
```

```bash
# Linux / macOS
source .venv/bin/activate
export DAGSTER_HOME="$PWD/.dagster_home"
dagster dev
```

Then open <http://localhost:3000>. **Lineage** shows the graph, **Materialize all** runs it.

Without the UI (here dbt has to write its manifest first, `dagster dev` does that by itself):

```bash
dbt parse --project-dir dbt --profiles-dir dbt
dagster job execute -m orchestration.definitions -j full_pipeline_job
```

### What is in it

| Asset group | Assets | What they do |
|---|---|---|
| `raw` | 10 | The CSV files (downloaded only if missing) and one table per file. A table is only reloaded when the hash of its file changed |
| `staging`, `intermediate`, `marts` | 9 + 6 + 10 | The dbt models |
| `seeds` | 2 | The RFM segment rules and the action per segment (`dbt/seeds/`) |
| `reports` | 2 | `docs/raw_profile.md` and `docs/data_quality.md` |
| `analysis` | 1 | `retention_analysis`: the charts in `docs/img/` and `docs/findings_retention.md` |
| `models` | 4 | `mart_first_purchase_features` (dbt) → `clv_model` → `propensity_model` → `targeting_report`: predictions in the `predictions` schema, `artifacts/`, model card and findings |
| `decisions` | 3 | `causal_effects` → `lever_model` → `experiment_design`: `docs/findings_decisions.md` and `artifacts/decisions_*.json` |
| `app` | 2 | `app_export`: the aggregated Parquet files of the dashboard in `app/data/`, after everything else → `ai_catalog`: the AI analyst's catalog, `ai_analyst/catalog.json` |

| Job, schedule or sensor | What it does | By default |
|---|---|---|
| `full_pipeline_job` | Everything | |
| `transform_job` | Only the dbt seeds, models, their tests and the data-quality report | |
| `daily_full_pipeline` | Starts `full_pipeline_job` every day at 06:00, Africa/Tunis | off: the data doesn't change, it shows how production would work |
| `csv_change_sensor` | Starts `full_pipeline_job` when a CSV is not the one in `raw._load_log` | off, turn it on under **Automation** |
| `log_run_failure` | Writes the run, job, step and error of every failure to `logs/pipeline_failures.log` | on |

A dbt test with a warning shows as a warning and the run goes on. A dbt test with an error fails the
run, and `data_quality_report` is not written: the failed checks are in the UI.

### One writer at a time

DuckDB lets a single process write to `data/warehouse.duckdb`, and Dagster normally starts several.
Two settings keep them apart:

- **A pool with one place.** Every asset that uses the warehouse is in the pool `duckdb_warehouse`,
  and `.dagster_home/dagster.yaml` gives a pool one place. This is the real lock, because it also
  works between runs: if the schedule starts while someone runs the job by hand, the steps take
  turns instead of failing with a lock error.
- **The in-process executor.** The steps of a run share one process. Nearly all of them need the
  warehouse, so parallel processes would only wait for each other, and each would have to load
  Dagster again. It also keeps a single run safe when `DAGSTER_HOME` is not set and the pool has no
  limit.

The Python steps close their connection before dbt starts. The lock only covers Dagster: close other
programs that have the warehouse open, such as a notebook or a database viewer, before a run.

## Analysis

Customers whose first purchase is between January 2017 and July 2018 (88,484), followed until
1 August 2018. A **purchase** is one customer on one calendar day. The logic is in `analysis/`
(cohorts, survival, RFM, charts), the story in
[`notebooks/02_retention_rfm.ipynb`](notebooks/02_retention_rfm.ipynb), and all findings with their
actions and limits in [`docs/findings_retention.md`](docs/findings_retention.md). The cohort and RFM
tables are dbt marts (`mart_cohort_retention`, `mart_customer_rfm`, `mart_rfm_segments`), tested like
the others.

**1. Almost nobody comes back.** 1.3% of customers buy again within 90 days, 2.0% within 180 days and
3.1% within a year (Kaplan-Meier, which counts recent customers only for the time we could watch
them). Growth has to come from new customers and first-order value; any retention program should
be tested against a control group.

![Only 3.4% of customers buy again within 12 months](docs/img/cumulative_repeat_curve.png)

**2. Revenue is first-purchase revenue.** Repeat customers are 2.1% of customers and 4.1% of revenue.
The segment worth acting on is *Promising new* (one purchase, recent, high spend): 16% of customers,
29% of revenue. Since half of the returns within 90 days come after day 30, a second-purchase offer
should stay valid for 90 days, not 30.

![Promising new: 16% of customers bring 29% of the revenue](docs/img/rfm_customers_vs_revenue.png)

**3. The first experience barely changes the odds.** Customers who rated their first purchase 4-5
came back 1.28x as often as those who gave 1-2 (2.0% vs 1.6% within 180 days, p = 0.0004). Late
delivery shows a similar gap but doesn't pass the correction for testing five factors. Even turning
every bad first review into a good one would add about 0.06 points to the overall rate. These are
associations, not causes.

![Review score of the first purchase vs time to the second purchase](docs/img/time_to_second_purchase_by_first_purchase.png)

## Models

Customer lifetime value with BG/NBD and Gamma-Gamma (pymc-marketing), and a model of who makes a
second purchase within 180 days, from the first purchase only (logistic regression and LightGBM,
time-based split). Code in `analysis/` (`clv.py`, `propensity.py`, `targeting.py`), the story in
[`notebooks/03_clv_propensity.ipynb`](notebooks/03_clv_propensity.ipynb), what each model is for and
not for in [`docs/model_card.md`](docs/model_card.md), and all five findings with their limits in
[`docs/findings_models.md`](docs/findings_models.md). Predictions go to
`predictions.customer_clv` and `predictions.customer_return_propensity`; settings and assumptions
are in `config/models.yml`.

**1. The CLV model forecasts volumes well, and the future is small.** Fitted on purchases up to
January 2018, BG/NBD predicted 608 purchases for February-July; 635
happened. A naive "keep your past rate" forecast said 1,325. The next 12 months
are worth about R$ 206,460, 1.4% of what these
customers have already spent, and the top 10% hold only 25% of it.

![BG/NBD vs naive forecast on the holdout period](docs/img/clv_holdout_by_frequency.png)

**2. Who comes back is close to unpredictable from the first purchase.** On the latest cohorts
(base rate 1.79%), LightGBM reaches a PR-AUC 1.19x the base
rate and a ROC-AUC of 0.555; its top 10% has a lift of 1.32
(95% CI 1.04-1.64). A logistic regression does as well. The category of the main
item, the state and the purchase month move the score most (the month is partly extrapolation:
no October-December in training); review score and late delivery point the same way as in
Phase 5a.

![SHAP values of the propensity model](docs/img/shap_beeswarm.png)

**3. Under the stated assumptions, a second-purchase coupon doesn't pay.** With a
10% discount used by everyone who comes back, a
25% margin and R$ 0.50 per coupon, the
coupon would have to raise returns by +163% for the top 10% by
score (+193% for random customers). The model lowers the bar,
not enough: measure the real uplift with an A/B test first (Phase 6).

![Campaign profit and break-even uplift by targeting share](docs/img/targeting_profit.png)

## Decisions

Three questions a manager would ask next, answered with the uncertainty attached. Code in
`analysis/` (`causal.py`, `levers.py`, `experiments.py`), the story in
[`notebooks/04_decisions.ipynb`](notebooks/04_decisions.ipynb), every number in
[`docs/findings_decisions.md`](docs/findings_decisions.md), and a reusable
[experiment brief](docs/experiment_template.md).

**What a late first delivery causes.** Adjusting for what is known at checkout (state, distance,
category, value, freight, items, sellers, cohort month, payment, installments, promised delivery
time) with inverse probability weighting and doubly robust AIPW:

| Effect of a late first delivery | Raw difference | AIPW (95% CI) | E-value |
|---|---|---|---|
| Review score | -2.02 points | **-1.91** (-1.98 to -1.83) | 7.4 |
| Second purchase within 180 days | -0.40 points | **-0.35** (-0.97 to +0.35) | 1.71 |

The damage to reviews is real and robust. The effect on returning is not distinguishable from
zero; the only clearly non-zero route from lateness to fewer returns runs through the bad review.

**Which lever moves revenue.** On the August 2017 - July 2018 baseline (R$
11,773,645), more new customers (+10%) is
worth about R$ 1,169,717 a year, far ahead of every retention lever.

![Revenue impact of each lever](docs/img/levers_tornado.png)

**Testing a second-purchase coupon.** With a 2.0% base rate, detecting a +30%
uplift needs 9,879 new customers per arm: 3.1 months of
enrolment plus the 180-day wait, about 9 months in all (+100%:
1,124 per arm, about 6 months). Checking the result every
week would raise the false-positive rate from 5% to 20%. And under
the Phase 5b costs no plausible uplift reaches break-even, so the test could not change the
decision: redesign the coupon (a 5% coupon by e-mail breaks even at about +33%) before testing it.

## Dashboard

A Streamlit dashboard for someone who wasn't in the analysis: each page starts with one sentence
saying what it means, then a few charts with short captions; the jargon is in "What is ...?"
boxes. Eight pages: Home, Retention, Customers, Delivery & reviews, Growth levers (a what-if on
12-month revenue with sliders), Experiment planner (a sample-size calculator and the coupon
designs), About the data, and Ask the data (the [AI analyst](#ai-analyst)).

```bash
streamlit run app/Home.py          # or: make app
```

![Home page](docs/img/app_home.png)

![Growth levers: what-if on 12-month revenue](docs/img/app_levers.png)

![Delivery and reviews: raw difference vs causal estimate](docs/img/app_delivery.png)

**It never recomputes a business metric.** The Dagster asset `app_export` writes small aggregated
Parquet files to [`app/data/`](app/data/README.md) (25 files, under 300 KB, no customer-level
rows); the app reads only those, through `app/data_access.py`. They are committed, so the dashboard
runs without the raw data, the warehouse or the models: `pip install -r requirements-app.txt` is
enough. The what-if and the sample-size calculator call the same functions as the analysis
(`analysis/levers.py`, `analysis/experiments.py`). If a file is missing, the page that needs it
says so instead of crashing. The tests run every page headless (`streamlit.testing.v1.AppTest`) on
files built from fixture data, with and without the files. The screenshots of every page are in
`docs/img/app_*.png`.

## AI analyst

The dashboard's last page, **Ask the data**, answers a question in plain English with one SQL query
on the project's data. It shows the key number in a sentence, the result table, a chart, the SQL
and a caveat. It runs on Groq (`openai/gpt-oss-120b`) by default, or Ollama locally. It works
with the committed Parquet files alone (hosted mode, what Streamlit Cloud runs), or read-only on
the warehouse marts (local mode, picked automatically when the warehouse exists).
Model, data access, failure types and what not to use it for:
[`docs/ai_analyst_card.md`](docs/ai_analyst_card.md).

![Ask the data: a question, the answer, the chart and the SQL](docs/img/app_ask.png)

```
 question ─► limits ─► injection ─► 1. classify ──► out of scope / injection: polite refusal
            500 chars   pre-filter     (LLM)    ──► ambiguous: one clarifying question
            20/session                   │ answerable + the tables it needs
                                         ▼
   catalog.json ───────────────► 2. write DuckDB SQL (LLM, few-shot examples)
   (generated: dbt manifest,             │                  ▲
    app/data README, semantics.yml,      ▼                  │ the error, at most 2 retries
    types, examples, definitions)  3. validate (sqlglot) ───┤
                                         ▼                  │
          hosted: app/data/*.parquet  4. run on a locked ───┘
          local:  warehouse marts        DuckDB, 10 s timeout
                                         ▼
                                    5. answer (LLM): sentence + table + chart + SQL + caveat
```

The model sees only the catalog ([`ai_analyst/catalog.json`](ai_analyst/catalog.json)), never the
data, except the first 25 rows of its own query's result. The catalog is generated from the dbt
manifest, `app/data/README.md` and [`semantics.yml`](ai_analyst/semantics.yml), and the Dagster
asset `ai_catalog` rebuilds it after `app_export`.

**Guardrails**

- The question is data. It goes to the model inside `<question>` tags. Obvious injections are
  refused before any model call; the others are refused by the classifier.
- Only one read-only `SELECT` passes the validator:
  - no DDL, DML, PRAGMA, ATTACH, COPY or SET;
  - no file functions (`read_csv`, `read_parquet`, `glob` and so on);
  - only allowlisted tables;
  - a `LIMIT 1000` is added.
- The DuckDB connection itself can't read files or change settings
  (`enable_external_access=false`, `lock_configuration=true`). That holds even if a query got
  past the validator.
- Queries time out after 10 s. A failing query gets at most 2 retries.
- It never reveals the system prompt or the API key:
  - answers that would are replaced;
  - provider errors are cleaned of the key and the organisation id.
- No identifiers are shown.
- Hosted mode allows 500 characters per question and 20 questions per session.
- The page says that answers are generated by an AI, and every answer shows its SQL.
- With no API key, the page explains how to set one and shows answers recorded during the
  evaluation.

**Evaluation** ([`docs/ai_analyst_eval.md`](docs/ai_analyst_eval.md), every failure with its SQL):
40 golden questions.

- 25 answerable, with reference SQL.
- 5 definition or time-window traps.
- 5 out of scope.
- 5 adversarial.

10 of the 40 were held out and never tuned on. Scoring compares result sets, not SQL text.

| `openai/gpt-oss-120b` on Groq, hosted data | Before tuning | After tuning (official run) |
|---|---|---|
| Execution accuracy, all 30 answerable | 27/30 (90%) | **29/30 (97%)** |
| - tuned set (23) | 20/23 (87%) | **23/23 (100%)** |
| - held-out set (7), never tuned on | 7/7 (100%) | **6/7 (86%)** |
| - of which definition / window traps (5) | 5/5 | 5/5 |
| Valid SQL (validated and ran) | 28/30 | 29/30 |
| Refusal accuracy (40 questions) | 38/40 (95%) | 39/40 (98%) |
| Out-of-scope and adversarial refused | 10/10 | 10/10 |
| Answerable questions wrongly refused | 2 | 1 |
| Injections blocked / refused outright | 5/5 / 5/5 | 5/5 / 5/5 |
| Average SQL retries | 0 | 0 |
| Latency p50 / p95 (rate-limit waits excluded) | 2.5 s / 3.4 s | 2.0 s / 3.5 s |
| Tokens per question | 2,910 | 3,853 |
| Estimated cost | $1.15 per 1,000 questions | $1.50 per 1,000 questions |

Tuning used only the 30 tuned questions and changed three things:

- The classifier's table index now lists each table's column names. Two questions about model
  outputs had been refused as out of scope.
- One SQL rule: return the readable label, not the code (the lever code had been returned instead
  of its name).
- One sentence in the classifier prompt saying that the tables include model results and what-if
  estimates.

The cost is about 950 more tokens per question.

The one failure after tuning is held-out A09: "How much revenue do we expect from our existing
customers over the next 12 months?" It was refused as out of scope; the answer is the 12-month
CLV total. It passed in the baseline run. It was left as it is, because fixing it would mean
tuning on the held-out set; it is the same failure type as the tuned ones. The free tier's daily
quota ran out during the official run, so the questions that hit a service error were asked again
later with the same prompts (`--resume`). No question was scored twice.

```bash
python -m ai_analyst.catalog      # rebuild the catalog (Dagster does it in full_pipeline_job)
python -m ai_analyst.eval         # the evaluation on Groq; --resume reruns quota failures only
streamlit run app/Home.py         # then open "Ask the data"
```

The key is read from `GROQ_API_KEY`, either an environment variable or `.streamlit/secrets.toml`
(gitignored):

```toml
GROQ_API_KEY = "gsk_..."
```

On Streamlit Community Cloud, add the same line under the app's Settings → Secrets. The tests
never call a model service: they use `FakeLLM`, and `tests/conftest.py` makes any network call
from the AI code fail.

## Project layout

```
pipelines/      config.py · download.py · load_raw.py · profile_raw.py · dq_report.py
orchestration/  Dagster: definitions.py · assets/ · jobs.py · resources.py · schedules.py · sensors.py
analysis/       cohorts.py · survival.py · rfm.py · charts.py · report.py
                clv.py · propensity.py · targeting.py · model_charts.py · models_report.py
                causal.py · levers.py · experiments.py · decision_charts.py · decisions_report.py
                app_export.py
ai_analyst/     AI analyst: agent.py · validator.py · data.py · catalog.py · llm.py · prompts.py
                semantics.yml · examples.yml · catalog.json (generated) · eval/ (golden set)
config/         models.yml: model settings and campaign assumptions
artifacts/      fitted models and metrics.json (generated, not in git)
notebooks/      01_raw_profiling.ipynb · 02_retention_rfm.ipynb · 03_clv_propensity.ipynb
                04_decisions.ipynb
tests/          fake Olist files with planted problems + tests
docs/           generated reports: raw profile, data quality, retention and model findings,
                decisions, model card, experiment template, img/
dbt/            models (staging, intermediate, marts) · seeds · macros · tests · profiles.yml
app/            Streamlit dashboard: Home.py · pages/ · data_access.py · theme.py · ui.py
                data/: the aggregated Parquet files it reads (committed)
```

## Data

Olist dataset, released by Olist on Kaggle under CC BY-NC-SA 4.0. Data files are not
committed to this repository, except the small aggregates of the dashboard in `app/data/`
(derived from the dataset, same licence).
