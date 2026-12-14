"""Experiment toolkit: sample size, analysis (frequentist and Bayesian), guardrails, peeking.

Applied to the decision Olist faces: should we send new customers a second-purchase coupon? The
coupon test in `simulate_coupon_test` is SIMULATED: its true uplift is an assumption from
config/models.yml (experiments.simulated_true_uplift), not a measurement.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy import stats

from analysis.settings import settings

if TYPE_CHECKING:  # the dashboard imports this module without duckdb installed
    import duckdb


def _cfg() -> dict:
    return settings()["experiments"]


# ---------- sample size

def cohens_h(p1: float, p0: float) -> float:
    """Effect size for two proportions (arcsine scale), as statsmodels' proportion_effectsize."""
    return 2 * math.asin(math.sqrt(p1)) - 2 * math.asin(math.sqrt(p0))


def n_per_arm(p0: float, relative_uplift: float, alpha: float | None = None,
              power: float | None = None, two_sided: bool = True) -> int:
    """Customers per arm for a two-proportion z-test (normal approximation on Cohen's h, the
    method of statsmodels' NormalIndPower)."""
    alpha = _cfg()["alpha"] if alpha is None else alpha
    power = _cfg()["power"] if power is None else power
    h = abs(cohens_h(p0 * (1 + relative_uplift), p0))
    z_a = stats.norm.ppf(1 - alpha / (2 if two_sided else 1))
    # each arcsine-transformed proportion has variance 1/n, their difference 2/n
    return math.ceil(2 * ((z_a + stats.norm.ppf(power)) / h) ** 2)


def n_per_arm_above(p0: float, threshold: float, true_uplift: float,
                    alpha: float | None = None, power: float | None = None) -> int:
    """Customers per arm to show the uplift is ABOVE `threshold` (one-sided), if it truly is
    `true_uplift`. This is what a launch rule 'CI above break-even' needs."""
    alpha = _cfg()["alpha"] if alpha is None else alpha
    power = _cfg()["power"] if power is None else power
    h = abs(cohens_h(p0 * (1 + true_uplift), p0 * (1 + threshold)))
    return math.ceil(2 * ((stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)) / h) ** 2)


def monthly_new_customers(con: duckdb.DuckDBPyConnection, months: int = 6) -> float:
    """Average new customers per month over the last `months` months of the window."""
    return float(con.execute(
        """SELECT avg(new_customers) FROM (
               SELECT new_customers FROM marts.metrics_monthly
               WHERE is_in_analysis_window ORDER BY month_start DESC LIMIT $n)""",
        {"n": months}).fetchone()[0] or 0)


def duration_months(n_arm: int, per_month: float, follow_up_days: int = 180,
                    eligible_share: float | None = None) -> dict:
    share = _cfg()["eligible_share"] if eligible_share is None else eligible_share
    enroll = 2 * n_arm / (per_month * share) if per_month else math.inf
    return {"enrollment_months": enroll, "follow_up_months": follow_up_days / 30.4,
            "total_months": enroll + follow_up_days / 30.4}


# ---------- analysis

@dataclass
class ZTest:
    p_control: float
    p_treatment: float
    abs_uplift: float
    abs_ci: tuple[float, float]
    rel_uplift: float
    rel_ci: tuple[float, float]
    z: float
    p_value: float


def z_test(x_t: int, n_t: int, x_c: int, n_c: int, alpha: float | None = None) -> ZTest:
    """Two-proportion z-test (pooled SE for the test, unpooled for the interval). The relative
    uplift interval uses the log risk ratio."""
    alpha = _cfg()["alpha"] if alpha is None else alpha
    p_t, p_c = x_t / n_t, x_c / n_c
    pool = (x_t + x_c) / (n_t + n_c)
    se_pool = math.sqrt(pool * (1 - pool) * (1 / n_t + 1 / n_c))
    z = (p_t - p_c) / se_pool if se_pool else 0.0
    zc = stats.norm.ppf(1 - alpha / 2)
    se = math.sqrt(p_t * (1 - p_t) / n_t + p_c * (1 - p_c) / n_c)
    if x_t and x_c:
        se_log = math.sqrt(1 / x_t - 1 / n_t + 1 / x_c - 1 / n_c)
        rr = p_t / p_c
        rel_ci = (rr * math.exp(-zc * se_log) - 1, rr * math.exp(zc * se_log) - 1)
    else:
        rel_ci = (-math.inf, math.inf)
    return ZTest(p_c, p_t, p_t - p_c, (p_t - p_c - zc * se, p_t - p_c + zc * se),
                 p_t / p_c - 1 if p_c else math.inf, rel_ci, z, 2 * stats.norm.sf(abs(z)))


def posterior(x_t: int, n_t: int, x_c: int, n_c: int, draws: int | None = None,
              seed: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Draws of the two rates, Beta-binomial with a uniform Beta(1, 1) prior on each."""
    rng = np.random.default_rng(settings()["random_seed"] if seed is None else seed)
    draws = draws or _cfg()["prior_draws"]
    return (rng.beta(1 + x_t, 1 + n_t - x_t, draws), rng.beta(1 + x_c, 1 + n_c - x_c, draws))


def bayes(x_t: int, n_t: int, x_c: int, n_c: int, threshold: float = 0.0,
          draws: int | None = None, seed: int | None = None) -> dict:
    """Probability that treatment beats control (and beats it by more than `threshold`, relative),
    and the expected loss of each choice."""
    pt, pc = posterior(x_t, n_t, x_c, n_c, draws, seed)
    rel = pt / pc - 1
    return {
        "p_treatment_better": float((pt > pc).mean()),
        "p_uplift_above_threshold": float((rel > threshold).mean()),
        "threshold": threshold,
        # what we lose, on average, if we pick this arm and the other one is better
        "expected_loss_choose_treatment": float(np.maximum(pc - pt, 0).mean()),
        "expected_loss_choose_control": float(np.maximum(pt - pc, 0).mean()),
        "rel_uplift_median": float(np.median(rel)),
        "rel_uplift_95": [float(np.percentile(rel, 2.5)), float(np.percentile(rel, 97.5))],
    }


def guardrail(treatment: np.ndarray, control: np.ndarray, tolerance: float | None = None,
              alpha: float | None = None) -> dict:
    """A metric that must not fall (e.g. margin per customer). 'fail' when the whole interval of
    the difference is below -tolerance, 'pass' when it is all above, else 'inconclusive'."""
    tolerance = _cfg()["guardrail_tolerance"] if tolerance is None else tolerance
    alpha = _cfg()["alpha"] if alpha is None else alpha
    diff = float(treatment.mean() - control.mean())
    se = math.sqrt(treatment.var(ddof=1) / len(treatment) + control.var(ddof=1) / len(control))
    zc = stats.norm.ppf(1 - alpha / 2)
    lo, hi = diff - zc * se, diff + zc * se
    status = "fail" if hi < -tolerance else ("pass" if lo >= -tolerance else "inconclusive")
    return {"difference": diff, "ci": [lo, hi], "tolerance": tolerance, "status": status,
            "treatment_mean": float(treatment.mean()), "control_mean": float(control.mean())}


# ---------- peeking

def peeking_simulation(simulations: int | None = None, weeks: int | None = None,
                       per_arm_per_week: int | None = None, base_rate: float | None = None,
                       alpha: float | None = None, seed: int | None = None) -> dict:
    """A/A tests (no real difference), checked every week. Returns the share that ever looked
    significant: with a naive check every week, at the end only (fixed horizon), and with a
    simple alpha-spending rule (each of the K looks uses alpha / K, Bonferroni)."""
    p = _cfg()["peeking"]
    sims, k = simulations or p["simulations"], weeks or p["weeks"]
    n_w, rate = per_arm_per_week or p["customers_per_arm_per_week"], base_rate or p["base_rate"]
    alpha = _cfg()["alpha"] if alpha is None else alpha
    rng = np.random.default_rng(settings()["random_seed"] if seed is None else seed)

    a = rng.binomial(n_w, rate, (sims, k)).cumsum(axis=1)
    b = rng.binomial(n_w, rate, (sims, k)).cumsum(axis=1)
    n = n_w * np.arange(1, k + 1)
    pool = (a + b) / (2 * n)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.abs((a - b) / n / np.sqrt(pool * (1 - pool) * 2 / n))
    z = np.nan_to_num(z)
    naive_cut, spend_cut = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(1 - alpha / (2 * k))
    ever = np.maximum.accumulate(z > naive_cut, axis=1)
    return {
        "simulations": sims, "weeks": k, "per_arm_per_week": n_w, "base_rate": rate,
        "alpha": alpha,
        "naive_every_week": float((z > naive_cut).any(axis=1).mean()),
        "fixed_horizon": float((z[:, -1] > naive_cut).mean()),
        "alpha_spending": float((z > spend_cut).any(axis=1).mean()),
        "naive_by_looks": ever.mean(axis=0).tolist(),  # false positives after 1, 2, ... looks
        "alpha_spending_cutoff_z": float(spend_cut),
    }


# ---------- the coupon decision

def design_terms(design: dict | None = None) -> dict:
    """A coupon design: margin, discount and sending cost; missing keys from `targeting`."""
    t = settings()["targeting"]
    d = design or {}
    return {k: d.get(k, t[k]) for k in ("margin_rate", "discount_rate", "send_cost")}


def coupon_profit_per_customer(uplift, p0: float, value: float,
                               design: dict | None = None) -> np.ndarray:
    """Expected profit (BRL) of sending one new customer a coupon, as in Phase 5b's simulation:
    extra purchases earn the margin, every redeemed coupon costs the discount, sending costs."""
    t = design_terms(design)
    u = np.asarray(uplift, dtype=float)
    return p0 * value * (u * t["margin_rate"] - (1 + u) * t["discount_rate"]) - t["send_cost"]


def break_even_uplift(p0: float, value: float, design: dict | None = None) -> float:
    t = design_terms(design)
    return (t["send_cost"] / (p0 * value) + t["discount_rate"]) / (
        t["margin_rate"] - t["discount_rate"])


def simulate_coupon_test(p0: float, value_sample: np.ndarray, n_arm: int,
                         true_uplift: float | None = None, seed: int | None = None) -> dict:
    """SIMULATED test: n_arm customers per arm; control returns at p0, treatment at
    p0 * (1 + true_uplift). Second-purchase values are drawn from real second purchases, and
    margin per customer follows the Phase 5b assumptions."""
    t = settings()["targeting"]
    u = _cfg()["simulated_true_uplift"] if true_uplift is None else true_uplift
    rng = np.random.default_rng(settings()["random_seed"] if seed is None else seed)
    y_c = rng.random(n_arm) < p0
    y_t = rng.random(n_arm) < min(p0 * (1 + u), 1)
    v_c = rng.choice(value_sample, n_arm)
    v_t = rng.choice(value_sample, n_arm)
    margin_c = y_c * v_c * t["margin_rate"]
    margin_t = y_t * v_t * (t["margin_rate"] - t["discount_rate"]) - t["send_cost"]
    return {"true_uplift": u, "n_per_arm": n_arm,
            "x_treatment": int(y_t.sum()), "x_control": int(y_c.sum()),
            "margin_treatment": margin_t, "margin_control": margin_c}


def value_of_test(p0: float, value: float, customers_per_year: float, n_arm: int,
                  design: dict | None = None, seed: int | None = None) -> dict:
    """Compare launching the coupon blindly with testing it first, under the prior belief about
    its uplift in config (experiments.uplift_prior, an assumption).

    - expected profit of a blind launch = average yearly profit over the prior;
    - expected loss of a blind launch = average loss in the worlds where it doesn't pay;
    - cost of the test = expected loss on the coupons sent to the treatment arm;
    - value of perfect information (EVPI) = how much knowing the true uplift is worth at most.
    """
    cfg = _cfg()
    rng = np.random.default_rng(settings()["random_seed"] if seed is None else seed)
    prior = cfg["uplift_prior"]
    u = np.clip(rng.normal(prior["mean"], prior["sd"], cfg["prior_draws"]), 0, None)
    per_customer = coupon_profit_per_customer(u, p0, value, design)
    yearly = per_customer * customers_per_year
    best_blind = max(float(yearly.mean()), 0.0)
    return {
        "design": (design or {}).get("name", "targeting section"),
        "break_even_uplift": break_even_uplift(p0, value, design),
        "prior": prior, "p_coupon_pays": float((yearly > 0).mean()),
        "blind_launch_expected_profit": float(yearly.mean()),
        "blind_launch_expected_loss": float(np.maximum(-yearly, 0).mean()),
        "test_cost": float(np.maximum(-per_customer, 0).mean() * n_arm),
        "evpi": float(np.maximum(yearly, 0).mean() - best_blind),
        "customers_per_year": customers_per_year,
    }


def power_curve(p0: float, uplifts: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"relative_uplift": uplifts,
                         "n_per_arm": [n_per_arm(p0, u) for u in uplifts]})
