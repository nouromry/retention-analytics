"""Phase 5b: CLV and return propensity.

Leakage is checked on the fake Olist files (the dbt-built feature mart). Everything statistical
runs on a synthetic warehouse (tests/synthetic.py) with a planted signal: late delivery of the
first purchase halves the chance of coming back.
"""
import json
from pathlib import Path

import dagster as dg
import duckdb
import numpy as np
import pandas as pd
import pytest

from analysis import models_report, propensity
from tests.synthetic import make_warehouse

# ---------- leakage, on the dbt-built fake data

@pytest.fixture(scope="module")
def features(dbt_warehouse) -> pd.DataFrame:
    with duckdb.connect(str(dbt_warehouse), read_only=True) as con:
        return con.execute("SELECT * FROM marts.mart_first_purchase_features").df() \
            .set_index("customer_unique_id")


def test_no_feature_comes_from_after_the_first_purchase(features):
    assert (features.last_source_purchase_date <= features.first_purchase_date).all()
    # u1 came back on 2017-03-01 for R$ 72.40: none of that may show up
    u1 = features.loc["u1"]
    assert str(u1.first_purchase_date)[:10] == "2017-01-05"
    assert float(u1.order_value) == pytest.approx(100.30)
    assert (u1.n_orders, u1.is_late, u1.review_score) == (1, False, 5)


def test_a_split_checkout_is_one_first_purchase(features):
    u4 = features.loc["u4"]  # o4 + o5 on the same day, two sellers, o5 late, no review
    assert (u4.n_orders, u4.n_sellers, u4.is_late) == (2, 2, True)
    assert float(u4.order_value) == pytest.approx(100.30)
    assert pd.isna(u4.review_score)
    # the main item (the most expensive) is from s1, whose zip 13023 has no coordinates
    assert pd.isna(u4.seller_distance_km)


def test_model_features_are_first_purchase_columns_only():
    assert set(propensity.FEATURES).isdisjoint(
        {"second_purchase_date", "label", "features_known_at", "last_source_purchase_date"})
    assert set(propensity.AFTER_PURCHASE) <= set(propensity.FEATURES)


# ---------- synthetic warehouse

@pytest.fixture(scope="module")
def synthetic(tmp_path_factory) -> Path:
    return make_warehouse(tmp_path_factory.mktemp("synthetic") / "warehouse.duckdb")


@pytest.fixture(scope="module")
def dataset(synthetic) -> pd.DataFrame:
    with duckdb.connect(str(synthetic), read_only=True) as con:
        return propensity.dataset(con)


def test_label_population_is_fully_observed(dataset):
    # first purchase at least 180 days before the end of the window (2018-07-31)
    assert dataset.first_purchase_date.max() <= pd.Timestamp("2018-02-01")
    gap = (dataset.second_purchase_date - dataset.first_purchase_date).dt.days
    assert (dataset.label == gap.le(180).fillna(False).astype(int)).all()


def test_time_split_has_no_overlap(dataset):
    split = propensity.time_split(dataset)
    assert split.train.first_purchase_date.max() < split.test_start
    assert split.test.first_purchase_date.min() >= split.test_start
    assert set(split.train.customer_unique_id).isdisjoint(split.test.customer_unique_id)
    assert len(split.train) + len(split.test) == len(dataset)


def test_models_recover_the_planted_signal(dataset):
    split = propensity.time_split(dataset)
    test = split.test
    late = test.is_late == 1
    observed = test.label[late].mean() / test.label[~late].mean()
    assert 0.3 < observed < 0.75  # the data itself: about half

    logistic = propensity.logistic_model().fit(split.train[propensity.FEATURES],
                                               split.train.label)
    lgbm = propensity.fit_lgbm(split.train, params={"num_leaves": 7, "min_child_samples": 100})
    for p in (logistic.predict_proba(test[propensity.FEATURES])[:, 1], lgbm.predict_proba(test)):
        p = propensity.prior_correct(p, split.train.label.mean())
        assert 0.3 < p[late].mean() / p[~late].mean() < 0.75
        assert propensity.evaluate(test.label, p, split.train.label.mean(),
                                   with_ci=False)["roc_auc"] > 0.55


def test_lightgbm_is_reproducible(dataset):
    split = propensity.time_split(dataset)
    a = propensity.fit_lgbm(split.train).predict_proba(split.test)
    b = propensity.fit_lgbm(split.train).predict_proba(split.test)
    assert np.array_equal(a, b)


def test_lift_and_random_expectation():
    y = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 1])
    score = np.linspace(1, 0, 10)  # the first customer is ranked first
    t = propensity.lift_table(y, score, (0.1,))["top10"]
    assert (t["customers"], t["return_rate"], t["lift"], t["capture"]) == (1, 1.0, 5.0, 0.5)
    assert propensity.random_expectation(y)["top10"]["lift"] == 1.0


def test_prior_correction_undoes_balanced_weights():
    # with balanced weights a customer at the base rate scores 0.5
    assert propensity.prior_correct(np.array([0.5]), 0.02)[0] == pytest.approx(0.02)


# ---------- end to end, through the Dagster assets

@pytest.fixture(scope="module")
def models_run(synthetic, tmp_path_factory):
    from orchestration.assets.models import clv_model, propensity_model, targeting_report
    from orchestration.resources import PipelinePaths

    out = tmp_path_factory.mktemp("models")
    paths = PipelinePaths(warehouse=str(synthetic), csv_dir=str(out), docs_dir=str(out / "docs"),
                          log_dir=str(out / "logs"), dbt_target_dir=str(out / "target"),
                          artifacts_dir=str(out / "artifacts"))
    result = dg.materialize([clv_model, propensity_model, targeting_report],
                            resources={"paths": paths})
    assert result.success
    return out


def test_clv_predictions_table(models_run, synthetic):
    with duckdb.connect(str(synthetic), read_only=True) as con:
        clv = con.execute("SELECT * FROM predictions.customer_clv").df()
        n_customers = con.execute(
            "SELECT count(DISTINCT customer_unique_id) FROM marts.fct_orders").fetchone()[0]
    assert list(clv.columns) == ["customer_unique_id", "p_alive", "expected_purchases_12m",
                                 "expected_spend", "clv_12m", "clv_decile"]
    assert len(clv) == n_customers and clv.customer_unique_id.is_unique
    assert clv.clv_12m.ge(0).all() and clv.p_alive.between(0, 1).all()
    assert sorted(clv.clv_decile.unique()) == list(range(1, 11))


def test_propensity_scores_table(models_run, synthetic):
    with duckdb.connect(str(synthetic), read_only=True) as con:
        scores = con.execute("SELECT * FROM predictions.customer_return_propensity").df()
    assert scores.first_purchase_date.min() >= pd.Timestamp("2017-10-01")
    assert scores.p_return_180d.between(0, 1).all()


def test_metrics_json_has_the_expected_keys(models_run):
    m = json.loads((models_run / "artifacts" / "metrics.json").read_text(encoding="utf-8"))
    assert {"generated_at", "random_seed", "analysis_window", "clv", "propensity",
            "targeting"} <= set(m)
    assert {"holdout", "gamma_gamma_check", "total_clv_12m", "top10_share",
            "by_segment"} <= set(m["clv"])
    assert {"predicted_bgnbd", "predicted_naive", "actual_purchases"} <= set(m["clv"]["holdout"])
    assert {"split", "features", "models", "shap_top3", "phase_5a_comparison"} <= set(
        m["propensity"])
    assert {"logistic", "lightgbm", "lightgbm_purchase_time", "random_expected"} <= set(
        m["propensity"]["models"])
    lg = m["propensity"]["models"]["lightgbm"]
    assert {"pr_auc", "roc_auc", "brier", "top10", "top20", "ci95"} <= set(lg)
    assert "accuracy" not in json.dumps(m)
    assert {"assumptions", "top10", "best_share", "scenarios"} <= set(m["targeting"])


def test_documents_and_charts_are_written(models_run):
    docs = models_run / "docs"
    findings = (docs / "findings_models.md").read_text(encoding="utf-8")
    assert findings.count("\n### ") == 5 and "## Limits" in findings
    card = (docs / "model_card.md").read_text(encoding="utf-8")
    assert "Do not use for" in card and "Split (by time)" in card
    names = {p.name for p in (docs / "img").iterdir()}
    assert set(models_report.CHARTS.values()) <= names
    for name in ("propensity_models.joblib", "clv_bgnbd.nc", "clv_gamma_gamma.nc"):
        assert (models_run / "artifacts" / name).stat().st_size > 0
