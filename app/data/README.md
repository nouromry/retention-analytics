# Dashboard data

Small, aggregated Parquet files read by the Streamlit dashboard (`app/`). The app reads only these
files, through `app/data_access.py`, and never recomputes a business metric.

**How they are made.** The Dagster asset `app_export` (group `app`, the last step of
`full_pipeline_job`) writes them from the marts of the DuckDB warehouse and the saved results in
`artifacts/` (models and decisions) and `dbt/target/` (data-quality tests). The code is in
[`analysis/app_export.py`](../../analysis/app_export.py). Without Dagster:

```bash
python -m analysis.app_export
```

If an input is missing (e.g. the models were never run), that file isn't written and the page that
needs it says so instead of crashing.

**No customer-level rows.** Every file is an aggregate. The export refuses to write a file with a
`customer_unique_id`, `customer_id` or `order_id` column. All 25 files together are under 300 KB.
They are committed so the dashboard runs without the raw data or the warehouse.

Analysis window: first purchases from January 2017 to July 2018, data as of 1 August 2018.

| File | What it contains | Built from |
|---|---|---|
| `kpis` | One row: revenue, orders, customers, late-delivery rate, average review, 180-day return rate (Kaplan-Meier, with 95% interval), window | `marts.fct_orders` |
| `monthly_metrics` | Orders, revenue, new and returning customers per month | `marts.metrics_monthly` |
| `cohort_retention` | Share of each monthly cohort buying again, by month since the first purchase. Only fully observed cells: the dashboard leaves the others blank | `marts.mart_cohort_retention` |
| `km_curves` | Chance of a second purchase by day 0-365 (Kaplan-Meier), overall and by review, delivery, state, payment and freight share, with 95% bands | `marts.fct_orders` (first and second purchases) |
| `km_groups` | Per group: customers, 180-day repeat rate (Kaplan-Meier and Wilson intervals), `too_small` flag | `marts.fct_orders` (first and second purchases) |
| `km_factors` | Per factor: best and worst group, gap in points, log-rank p-value | `marts.fct_orders` (first and second purchases) |
| `rfm_segments` | RFM segments: definition, suggested action, share of customers and revenue, averages | `marts.mart_rfm_segments` |
| `rfm_grid` | Customers and revenue per recency score x spend score (5 x 5) | `marts.mart_customer_rfm` |
| `clv_summary` | Total 12-month CLV, holdout check, share held by the top 10% | `artifacts/clv_metrics.json` |
| `clv_segments` | 12-month CLV by RFM segment | `artifacts/clv_metrics.json` |
| `clv_deciles` | 12-month CLV by CLV decile | `artifacts/clv_metrics.json` |
| `propensity_summary` | Return-propensity model quality (PR-AUC, lift in the top 10%, ...) | `artifacts/propensity_metrics.json` |
| `propensity_gains` | Share of returners found vs share of customers contacted, per model | `artifacts/propensity_metrics.json` |
| `targeting_curve` | Coupon targeting: returners and profit by share contacted, model vs random | `artifacts/targeting_metrics.json` |
| `causal_effects` | Effect of a late first delivery on review score and on returning: raw difference, IPW, AIPW, with 95% intervals and E-values | `artifacts/decisions_causal.json` |
| `causal_summary` | Sample sizes, balance before and after weighting, mediation through the review | `artifacts/decisions_causal.json` |
| `lever_baseline` | 12-month revenue baseline for the what-if, and the causal late-delivery effect | `artifacts/decisions_levers.json` |
| `lever_tornado` | Each lever at a low, plausible and high size, in R$ | `artifacts/decisions_levers.json` |
| `lever_sensitivity` | Each lever over a range of sizes | `artifacts/decisions_levers.json` |
| `experiment_summary` | Inputs of the experiment design: base rate, volume, alpha, power | `artifacts/decisions_experiments.json` |
| `experiment_sizes` | Sample size and duration per uplift to detect | `artifacts/decisions_experiments.json` |
| `experiment_designs` | Coupon designs: break-even uplift, chance the coupon pays, value of a test, `worth_testing` | `artifacts/decisions_experiments.json` |
| `peeking` | False-positive rate when results are checked N times (simulation) | `artifacts/decisions_experiments.json` |
| `data_quality_tests` | Every dbt test of the last build: model, status, failing rows, severity | `dbt/target/run_results.json` |
| `data_quality_summary` | Number of tests per status | `dbt/target/run_results.json` |

## Data source and licence

Built from the [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce),
licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). These files
are derived from it and shared under the same licence: attribution, non-commercial use, share
alike.
