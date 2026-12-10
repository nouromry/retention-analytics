# Model card

_Generated from `artifacts/metrics.json` on 2026-12-09. Random seed
42: in one run the models are deterministic; rebuilding the marts can move
metrics in the 7th significant digit (DuckDB adds floating-point numbers in parallel)._

## 1. Customer lifetime value (BG/NBD + Gamma-Gamma)

| | |
|---|---|
| **Purpose** | Forecast repeat purchases and revenue of existing customers over the next 12 months. |
| **Code / output** | `analysis/clv.py` · table `predictions.customer_clv` · `artifacts/clv_bgnbd.nc`, `artifacts/clv_gamma_gamma.nc` |
| **Data** | Revenue orders in `marts.fct_orders`; a purchase is one customer on one calendar day. |
| **Population** | 88,484 customers whose first purchase is between 2017-01-01 and 2018-07-31. |
| **Inputs** | frequency (repeat purchase days), recency and T in days, average repeat purchase value. |
| **Fit** | pymc-marketing `BetaGeoModel` and `GammaGammaModel`, MAP estimates. Gamma-Gamma on the 1,879 repeat customers only. |
| **Validation** | Fit to 2018-01-31, predict to 2018-07-31: 608 purchases predicted, 635 actual (-4.2%). Naive past-rate baseline: 1,325 (+108.7%). Mean absolute error per customer 0.0243 vs 0.0371. |
| **Assumption check** | Gamma-Gamma needs spend independent of frequency: correlation 0.002 (Pearson), 0.048 (Spearman) on 1,879 repeat customers. |
| **Result** | 12-month CLV, 1% monthly discount: R$ 206,460 in total, 1.4% of past spend; top 10% hold 25%. |
| **Known limits** | No uncertainty bands (MAP). `p_alive` = 1 for every one-time buyer by construction. One-time buyers get the average spend, not their own. No new customers in the forecast. |
| **Do not use for** | Promises or decisions about one customer; ranking one-time buyers against each other (they differ only by first-purchase date); forecasting revenue from new customers. |

## 2. Return propensity (logistic regression and LightGBM)

| | |
|---|---|
| **Purpose** | Rank customers by their chance of a second purchase (another day) within 180 days of the first. |
| **Code / output** | `analysis/propensity.py` · table `predictions.customer_return_propensity` (test cohorts) · `artifacts/propensity_models.joblib` |
| **Data** | `marts.mart_first_purchase_features`: first purchase only (tested in dbt: no later order is read). |
| **Population** | 50,192 customers whose first purchase is at least 180 days before 2018-07-31, so the label is fully observed. |
| **Features** | order_value, n_items, freight_share, n_sellers, installments, days_to_deliver, days_late, review_score, seller_distance_km, purchase_month, purchase_weekday, used_voucher, is_late, has_review_comment, main_category, payment_type, customer_state. Known only after delivery: days_to_deliver, days_late, is_late, review_score, has_review_comment. |
| **Split (by time)** | Train: first purchase 2017-01-05 to 2017-09-30 (26,008 customers, base rate 2.22%). Test: 2017-10-01 to 2018-02-01 (24,184, base rate 1.79%). No random split. |
| **Training** | Class weights (balanced), no resampling. Logistic regression on scaled numbers and one-hot categories. LightGBM tuned on 6 settings with 3-fold time-series cross-validation (chosen: {'num_leaves': 7, 'min_child_samples': 200}). Probabilities corrected for the class weights before calibration is measured. |
| **Test metrics, LightGBM** | PR-AUC 0.0212 = 1.19x base rate (95% CI 1.09-1.35) · ROC-AUC 0.555 (95% CI 0.53-0.58) · top 10%: lift 1.32 (95% CI 1.04-1.64), captures 13% · top 20%: lift 1.25, captures 25% · Brier 0.0176 (base rate alone 0.0176) |
| **Test metrics, logistic** | PR-AUC 0.0215 = 1.20x · ROC-AUC 0.558 · top 10% lift 1.27 · Brier 0.0177 |
| **Explainability** | SHAP top 3: main_category, customer_state, purchase_month. |
| **Known limits** | Very weak signal; 432 positives in the test period. Training and test cohorts differ in season (purchase month is extrapolated). 96 of 432 test returners came back before delivery and review were known. |
| **Do not use for** | Decisions about one customer; budget or revenue forecasts from the probabilities; claims that a feature *causes* returns. |

## 3. Campaign simulation

Assumptions (`config/models.yml`, not measured): discount 10%, margin
25%, R$ 0.50 per coupon, uplift +30%. Uplift
needed to break even, top 10% by score: +163%; random
customers: +193%.
