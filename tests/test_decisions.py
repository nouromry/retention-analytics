"""Phase 6: causal estimators, lever model and experiment toolkit.

The causal tests use data with KNOWN effects and confounding, so we can check that the adjusted
estimators find the truth where the naive difference does not.
"""
import json
import math

import dagster as dg
import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

from analysis import causal, experiments, levers
from analysis.settings import settings
from tests.synthetic import make_warehouse

TRUE_RISK_DIFF = -0.05
TRUE_REVIEW_DIFF = -1.5


@pytest.fixture(scope="module")
def confounded() -> pd.DataFrame:
    """x pushes up both the chance of being late and the outcomes, so the naive difference is
    biased upwards. The true effects of being late are TRUE_RISK_DIFF and TRUE_REVIEW_DIFF."""
    rng = np.random.default_rng(3)
    n = 30_000
    x = rng.normal(size=n)
    g = rng.choice(["a", "b", "c"], n)
    shift = pd.Series(g).map({"a": 0.0, "b": 0.5, "c": -0.5}).to_numpy()
    t = (rng.random(n) < 1 / (1 + np.exp(-(-2.0 + 1.2 * x + shift)))).astype(int)
    p = np.clip(0.25 + 0.08 * x + 0.05 * shift + TRUE_RISK_DIFF * t, 0.01, 0.99)
    return pd.DataFrame({
        "x": x, "g": g, "treated": t,
        "label": (rng.random(n) < p).astype(float),
        "review": 4.0 + 0.6 * x + TRUE_REVIEW_DIFF * t + rng.normal(0, 0.8, n),
    })


def _design(df):
    return causal.design(df, numeric=["x"], categorical=["g"])


def test_adjusted_estimators_recover_a_known_effect(confounded):
    x, t = _design(confounded), confounded.treated.to_numpy()
    est = causal.estimate(x, t, confounded.label.to_numpy())
    assert est.naive - TRUE_RISK_DIFF > 0.03          # the naive difference is clearly biased
    assert abs(est.ipw_ate - TRUE_RISK_DIFF) < 0.015
    assert abs(est.aipw_ate - TRUE_RISK_DIFF) < 0.01

    rev = causal.estimate(x, t, confounded.review.to_numpy())
    assert rev.naive - TRUE_REVIEW_DIFF > 0.3
    assert abs(rev.aipw_ate - TRUE_REVIEW_DIFF) < 0.05


def test_bootstrap_interval_covers_the_truth(confounded, monkeypatch):
    monkeypatch.setitem(settings()["causal"], "n_jobs", 1)
    x, t = _design(confounded), confounded.treated.to_numpy()
    y = confounded.label.to_numpy()
    ci = causal.bootstrap(x, t, {"label": (y, np.ones(len(y), bool))}, n=40)["label"]
    assert ci["aipw_ate"][0] < TRUE_RISK_DIFF < ci["aipw_ate"][1]
    assert not ci["naive"][0] < TRUE_RISK_DIFF < ci["naive"][1]


def test_weighting_balances_the_confounder(confounded):
    x, t = _design(confounded), confounded.treated.to_numpy()
    e = causal.propensity_scores(x, t)
    w = t / e + (1 - t) / (1 - e)
    frame = confounded[["x"]]
    assert abs(causal.smd(frame, t)["x"]) > 0.5
    assert abs(causal.smd(frame, t, w)["x"]) < 0.05


def test_evalue_known_values():
    assert causal.evalue_rr(2.0) == pytest.approx(2 + math.sqrt(2))
    assert causal.evalue_rr(0.5) == pytest.approx(2 + math.sqrt(2))  # protective works the same
    assert causal.evalue(0.8, [0.6, 1.1])["ci_limit"] == 1.0          # interval includes 1


def test_mediation_splits_a_known_effect():
    rng = np.random.default_rng(5)
    n = 40_000
    x = rng.normal(size=(n, 1))
    t = (rng.random(n) < 0.3).astype(float)
    m = 4 - 1.0 * t + 0.5 * x[:, 0] + rng.normal(0, 1, n)          # a = -1
    y = 0.2 - 0.01 * t + 0.02 * m + 0.01 * x[:, 0] + rng.normal(0, 0.05, n)  # direct, b = 0.02
    r = causal.mediation(x, t, m, y)
    assert r["a_late_on_review"] == pytest.approx(-1.0, abs=0.03)
    assert r["indirect"] == pytest.approx(-0.02, abs=0.002)
    assert r["direct"] == pytest.approx(-0.01, abs=0.002)


# ---------- experiments

@pytest.mark.parametrize(("p0", "uplift"), [(0.02, 0.3), (0.02, 1.0), (0.1, 0.1), (0.3, 0.05)])
def test_sample_size_matches_statsmodels(p0, uplift):
    reference = NormalIndPower().solve_power(
        effect_size=proportion_effectsize(p0 * (1 + uplift), p0), alpha=0.05, power=0.8, ratio=1)
    assert experiments.n_per_arm(p0, uplift, alpha=0.05, power=0.8) == math.ceil(reference)


def test_ztest_and_bayes_agree_in_direction():
    up = experiments.z_test(60, 1000, 40, 1000, alpha=0.05)
    assert up.abs_uplift > 0 and up.z > 0 and up.rel_ci[0] < up.rel_uplift < up.rel_ci[1]
    assert experiments.bayes(60, 1000, 40, 1000, draws=20_000)["p_treatment_better"] > 0.95
    down = experiments.z_test(40, 1000, 60, 1000, alpha=0.05)
    assert down.z < 0
    assert experiments.bayes(40, 1000, 60, 1000, draws=20_000)["p_treatment_better"] < 0.05


def test_guardrail_statuses():
    rng = np.random.default_rng(1)
    base = rng.normal(10, 2, 5000)
    assert experiments.guardrail(base - 1, base, 0.0)["status"] == "fail"
    assert experiments.guardrail(base + 1, base, 0.0)["status"] == "pass"
    assert experiments.guardrail(rng.normal(10, 2, 50), rng.normal(10, 2, 50),
                                 0.0)["status"] == "inconclusive"


def test_peeking_inflates_false_positives_and_the_fix_works():
    sim = experiments.peeking_simulation(simulations=3000, weeks=10, per_arm_per_week=500,
                                         base_rate=0.05, alpha=0.05, seed=11)
    assert sim["naive_every_week"] > 0.12
    assert 0.03 < sim["fixed_horizon"] < 0.07
    assert sim["alpha_spending"] <= 0.06
    assert sim["naive_by_looks"] == sorted(sim["naive_by_looks"])  # only grows with more looks


def test_break_even_is_where_profit_crosses_zero():
    be = experiments.break_even_uplift(0.02, 150.0)
    assert experiments.coupon_profit_per_customer(be, 0.02, 150.0) == pytest.approx(0, abs=1e-9)
    assert experiments.coupon_profit_per_customer(be + 0.1, 0.02, 150.0) > 0


# ---------- levers and the Dagster assets, on the synthetic warehouse

@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    return make_warehouse(tmp_path_factory.mktemp("decisions") / "warehouse.duckdb")


def test_lever_model_reproduces_baseline_revenue(synthetic):
    import duckdb

    with duckdb.connect(str(synthetic), read_only=True) as con:
        b = levers.baseline(con)
        actual = con.execute(
            """SELECT sum(order_value) FROM marts.fct_orders
               WHERE purchase_date BETWEEN DATE '2017-08-01' AND DATE '2018-07-31'"""
        ).fetchone()[0]
    zero = dict.fromkeys(levers.LEVERS, 0.0)
    assert b.new_customers > 1000
    assert levers.revenue(b, zero, late_effect=-0.01) == pytest.approx(actual)
    assert levers.revenue(b, {"new_customers_pct": 0.1}, -0.01) > b.revenue
    # fewer late deliveries only helps if lateness hurts
    assert levers.impact(b, "late_deliveries_reduction_pct", 0.3, late_effect=0.0) == 0


def test_decision_assets_run_end_to_end(synthetic, tmp_path, monkeypatch):
    from orchestration.assets.decisions import causal_effects, experiment_design, lever_model
    from orchestration.resources import PipelinePaths

    monkeypatch.setitem(settings()["causal"], "bootstrap", 20)
    monkeypatch.setitem(settings()["causal"], "n_jobs", 1)
    paths = PipelinePaths(warehouse=str(synthetic), csv_dir=str(tmp_path),
                          docs_dir=str(tmp_path / "docs"), log_dir=str(tmp_path / "logs"),
                          dbt_target_dir=str(tmp_path / "target"),
                          artifacts_dir=str(tmp_path / "artifacts"))
    # experiment_design waits for targeting_report in the full graph; here it is not selected
    result = dg.materialize([causal_effects, lever_model, experiment_design],
                            resources={"paths": paths},
                            selection=["causal_effects", "lever_model", "experiment_design"])
    assert result.success

    causal_json = json.loads((tmp_path / "artifacts" / "decisions_causal.json").read_text())
    # the synthetic warehouse halves the return rate of late customers (planted in synthetic.py)
    assert causal_json["effects"]["label"]["aipw_ate"] < 0
    ex = json.loads((tmp_path / "artifacts" / "decisions_experiments.json").read_text())
    assert ex["simulated_coupon_test"]["SIMULATED"] is True
    assert {"sample_size", "peeking", "value_of_test", "to_show_above_break_even"} <= set(ex)

    findings = (tmp_path / "docs" / "findings_decisions.md").read_text(encoding="utf-8")
    assert "SIMULATED" in findings and "## Limits" in findings
    charts = {p.name for p in (tmp_path / "docs" / "img").iterdir()}
    assert {"causal_dag.png", "levers_tornado.png", "experiment_peeking.png"} <= charts
