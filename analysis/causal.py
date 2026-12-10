"""What does a late first delivery cause? Observational estimates with stated assumptions.

Treatment T = the first purchase was delivered after the promised date. Outcomes: (a) the review
score of that purchase, (b) a second purchase within 180 days. Confounders X = what is known at
checkout (config/models.yml, causal.numeric / causal.categorical). We do NOT adjust for:
- the review score when the outcome is returning: it is a mediator (late -> bad review -> no
  return); adjusting for it would remove part of the effect we want to measure;
- days to deliver or days late: they define the treatment;
- anything known only later (review comment, delivery date).

Estimators: a logistic propensity score e(X) = P(T=1 | X), inverse probability weighting (IPW) and
doubly robust AIPW (the main estimate). The key assumption is "no unmeasured confounding": that X
captures everything that affects both lateness and the outcome. The E-value says how strong a
hidden confounder would have to be to explain the estimate away.
"""
import math
from dataclasses import dataclass, field

import duckdb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from analysis import propensity
from analysis.settings import settings

OUTCOMES = {"review_score": "review score of the first purchase",
            "label": "second purchase within 180 days"}


def _cfg() -> dict:
    return settings()["causal"]


def dataset(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """The Phase 5b population (label fully observed) with a known delivery outcome."""
    df = propensity.dataset(con)
    extra = con.execute(
        "SELECT customer_unique_id, promised_delivery_days "
        "FROM marts.mart_first_purchase_features"
    ).df()
    df = df.merge(extra, on="customer_unique_id", how="left")
    df = df[df.is_late.notna()].copy()  # not delivered or unusable dates: no treatment value
    df["treated"] = df.is_late.astype(int)
    df["purchase_cohort"] = df.first_purchase_date.dt.strftime("%Y-%m")
    df["promised_delivery_days"] = df.promised_delivery_days.astype(float)
    return df.reset_index(drop=True)


def design(df: pd.DataFrame, numeric: list[str] | None = None,
           categorical: list[str] | None = None) -> np.ndarray:
    """Confounders as one matrix: scaled numbers (+ missing flags), one-hot categories."""
    numeric = numeric or _cfg()["numeric"]
    categorical = categorical or _cfg()["categorical"]
    x = df[numeric + categorical].copy()
    if "order_value" in numeric:
        x["order_value"] = np.log1p(x.order_value.astype(float))
    for c in categorical:
        x[c] = x[c].astype(str)
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                              StandardScaler()), numeric),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30,
                              sparse_output=False), categorical),
    ])
    return pre.fit_transform(x).astype(float)


def _logit(x: np.ndarray, y: np.ndarray, start: LogisticRegression | None = None):
    """Logistic regression; `start` (a model fitted on the full sample) is where the optimizer
    begins. On a bootstrap resample that saves most iterations and changes nothing else."""
    model = LogisticRegression(C=1.0, max_iter=2000, warm_start=start is not None)
    if start is not None:
        model.coef_, model.intercept_ = start.coef_.copy(), start.intercept_.copy()
    return model.fit(x, y)


def propensity_model(x: np.ndarray, t: np.ndarray, start=None) -> LogisticRegression:
    return _logit(x, t, start)


def propensity_scores(x: np.ndarray, t: np.ndarray, start=None) -> np.ndarray:
    return propensity_model(x, t, start).predict_proba(x)[:, 1]


def _fit_outcome(x: np.ndarray, y: np.ndarray, binary: bool, start=None):
    return _logit(x, y, start) if binary else LinearRegression().fit(x, y)


def _predict(model, x: np.ndarray, binary: bool) -> np.ndarray:
    return model.predict_proba(x)[:, 1] if binary else model.predict(x)


@dataclass
class Estimate:
    naive: float
    ipw_ate: float
    aipw_ate: float
    aipw_att: float
    mu1: float  # AIPW mean outcome if everyone were late
    mu0: float  # ... if everyone were on time
    n: int
    n_treated: int
    ci: dict = field(default_factory=dict)


def outcome_models(x: np.ndarray, t: np.ndarray, y: np.ndarray, starts: dict | None = None) -> dict:
    """The two outcome models of AIPW: one on the late, one on the on-time customers."""
    binary = set(np.unique(y)) <= {0, 1}
    starts = starts or {}
    return {arm: _fit_outcome(x[t == arm], y[t == arm], binary, starts.get(arm))
            for arm in (0, 1)}


def estimate(x: np.ndarray, t: np.ndarray, y: np.ndarray, e: np.ndarray | None = None,
             starts: dict | None = None) -> Estimate:
    """Naive difference, IPW and AIPW on one sample. e is refitted when not given; `starts` are
    full-sample outcome models to warm-start from (bootstrap)."""
    binary = set(np.unique(y)) <= {0, 1}
    e = propensity_scores(x, t) if e is None else e
    e = np.clip(e, 1e-6, 1 - 1e-6)
    t1, t0 = t == 1, t == 0

    w1, w0 = t / e, (1 - t) / (1 - e)
    ipw = (w1 @ y) / w1.sum() - (w0 @ y) / w0.sum()

    models = outcome_models(x, t, y, starts)
    m1, m0 = _predict(models[1], x, binary), _predict(models[0], x, binary)
    psi1 = m1 + t * (y - m1) / e
    psi0 = m0 + (1 - t) * (y - m0) / (1 - e)
    att = np.sum(t * (y - m0) - (1 - t) * e / (1 - e) * (y - m0)) / t.sum()
    return Estimate(naive=float(y[t1].mean() - y[t0].mean()), ipw_ate=float(ipw),
                    aipw_ate=float(psi1.mean() - psi0.mean()), aipw_att=float(att),
                    mu1=float(psi1.mean()), mu0=float(psi0.mean()), n=len(y),
                    n_treated=int(t.sum()))


def trim_mask(e: np.ndarray, trim: tuple[float, float] | None = None) -> np.ndarray:
    lo, hi = trim or _cfg()["trim"]
    return (e >= lo) & (e <= hi)


def _resamples(n_rows: int, n: int, seed: int | None) -> list[np.ndarray]:
    """The bootstrap samples, drawn up front so the result doesn't depend on n_jobs."""
    rng = np.random.default_rng(settings()["random_seed"] if seed is None else seed)
    return [rng.integers(0, n_rows, n_rows) for _ in range(n)]


BOOT_NAMES = ["naive", "ipw_ate", "aipw_ate", "aipw_att", "mu1", "mu0", "ratio"]


def _one_round(x, t, outcomes: dict, starts: dict, i) -> dict:
    """One bootstrap sample: one propensity model, shared by all outcomes."""
    from threadpoolctl import threadpool_limits

    with threadpool_limits(1):  # the rounds already run in parallel
        if t[i].sum() < 10 or (1 - t[i]).sum() < 10:
            return {}
        xi, ti = x[i], t[i]
        e = propensity_scores(xi, ti, starts["propensity"])
        out = {}
        for name, (y, has) in outcomes.items():
            h = has[i]
            if ti[h].sum() < 10:
                continue
            b = estimate(xi[h], ti[h], y[i][h], e[h], starts[name])
            out[name] = (b.naive, b.ipw_ate, b.aipw_ate, b.aipw_att, b.mu1, b.mu0,
                         b.mu1 / b.mu0 if b.mu0 else np.nan)
        return out


def bootstrap(x: np.ndarray, t: np.ndarray, outcomes: dict[str, tuple[np.ndarray, np.ndarray]],
              n: int | None = None, seed: int | None = None) -> dict:
    """95% intervals for each outcome: resample customers, refit the propensity model and the
    outcome models each time. outcomes: name -> (y, rows where y is known)."""
    samples = _resamples(len(t), n or _cfg()["bootstrap"], seed)
    starts = {"propensity": propensity_model(x, t)}
    for name, (y, has) in outcomes.items():
        starts[name] = outcome_models(x[has], t[has], y[has])
    rounds = Parallel(n_jobs=_cfg().get("n_jobs", 1))(
        delayed(_one_round)(x, t, outcomes, starts, i) for i in samples)
    result = {}
    for name in outcomes:
        a = np.array([r[name] for r in rounds if name in r])
        result[name] = {k: [float(np.nanpercentile(a[:, j], 2.5)),
                            float(np.nanpercentile(a[:, j], 97.5))]
                        for j, k in enumerate(BOOT_NAMES)}
        result[name]["rounds"] = len(a)
    return result


# ---------- balance

def smd(df: pd.DataFrame, t: np.ndarray, w: np.ndarray | None = None) -> pd.Series:
    """Standardized mean difference per column, optionally weighted. |SMD| < 0.1 = balanced."""
    w = np.ones(len(t)) if w is None else w
    out = {}
    for c in df.columns:
        v = df[c].to_numpy(dtype=float)
        ok = ~np.isnan(v)
        a, b = ok & (t == 1), ok & (t == 0)
        if a.sum() < 2 or b.sum() < 2:
            continue
        m1, m0 = np.average(v[a], weights=w[a]), np.average(v[b], weights=w[b])
        # pooled SD of the unweighted groups, so before and after use the same yardstick
        s = math.sqrt((v[a].var() + v[b].var()) / 2)
        out[c] = (m1 - m0) / s if s > 0 else 0.0
    return pd.Series(out)


def balance_table(df: pd.DataFrame, t: np.ndarray, e: np.ndarray) -> pd.DataFrame:
    """|SMD| before and after IPW, per confounder (the largest level for a category)."""
    cfg = _cfg()
    cols = {}
    for c in cfg["numeric"]:
        cols[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    for c in cfg["categorical"]:
        for level, dummy in pd.get_dummies(df[c].astype(str), prefix=c).items():
            cols[(c, level)] = dummy.astype(float)
    frame = pd.DataFrame(cols)
    w = t / e + (1 - t) / (1 - e)
    before, after = smd(frame, t).abs(), smd(frame, t, w).abs()
    table = pd.DataFrame({"before": before, "after": after})
    table["variable"] = [k[0] if isinstance(k, tuple) else k for k in table.index]
    return table.groupby("variable")[["before", "after"]].max() \
        .sort_values("before", ascending=False)


# ---------- sensitivity

def evalue_rr(rr: float) -> float:
    """VanderWeele & Ding (2017): E-value of a risk ratio."""
    if not np.isfinite(rr) or rr <= 0:
        return float("nan")
    rr = rr if rr >= 1 else 1 / rr
    return float(rr + math.sqrt(rr * (rr - 1)))


def evalue(point_rr: float, ci: list[float]) -> dict:
    """E-value of the estimate, and of the confidence limit closest to 'no effect' (1 if the
    interval already includes no effect)."""
    lo, hi = ci
    limit = 1.0 if lo <= 1 <= hi else (lo if point_rr > 1 else hi)
    return {"point": evalue_rr(point_rr), "ci_limit": evalue_rr(limit) if limit != 1 else 1.0}


def rr_from_smd(d: float) -> float:
    """Approximate risk ratio for a standardized mean difference (VanderWeele 2017): exp(0.91 d)."""
    return math.exp(0.91 * d)


# ---------- mediation

def _wls(a: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted least squares with an intercept, through the (small) normal equations. lstsq
    copes with the one-hot columns adding up to the intercept."""
    a = np.column_stack([np.ones(len(y)), a])
    aw = a * w[:, None]
    return np.linalg.lstsq(aw.T @ a, aw.T @ y, rcond=None)[0][1:]


def mediation(x: np.ndarray, t: np.ndarray, m: np.ndarray, y: np.ndarray,
              w: np.ndarray | None = None) -> dict:
    """Product-of-coefficients decomposition on the probability scale (linear models).

    a = effect of late delivery on the review (adjusted for X); b = effect of the review on
    returning, holding lateness and X fixed; direct = effect of late delivery not through the
    review. indirect = a * b. Assumes linear effects without interaction, and no unmeasured
    confounding of late -> review, late -> return and review -> return.
    """
    w = np.ones(len(y)) if w is None else w
    a = _wls(np.column_stack([t, x]), m, w)[0]
    direct, b = _wls(np.column_stack([t, m, x]), y, w)[:2]
    total = direct + a * b
    return {"a_late_on_review": float(a), "b_review_on_return": float(b),
            "direct": float(direct), "indirect": float(a * b), "total": float(total),
            "share_mediated": float(a * b / total) if total else float("nan")}


def mediation_bootstrap(x, t, m, y, n: int | None = None, seed: int | None = None) -> dict:
    keys = ["direct", "indirect", "total", "share_mediated"]
    rows = []
    for i in _resamples(len(y), n or _cfg()["bootstrap"], seed):
        # a resample is the original rows counted 0, 1, 2... times: use the counts as weights
        r = mediation(x, t, m, y, np.bincount(i, minlength=len(y)).astype(float))
        rows.append([r[k] for k in keys])
    a = np.array(rows)
    return {k: [float(np.nanpercentile(a[:, j], 2.5)), float(np.nanpercentile(a[:, j], 97.5))]
            for j, k in enumerate(keys)}


# ---------- everything

@dataclass
class CausalResult:
    data: pd.DataFrame
    e: np.ndarray
    kept: np.ndarray
    balance: pd.DataFrame
    effects: dict
    mediation: dict
    summary: dict


def run(con: duckdb.DuckDBPyConnection) -> CausalResult:
    df = dataset(con)
    x_all = design(df)
    t_all = df.treated.to_numpy()
    e_all = propensity_scores(x_all, t_all)
    kept = trim_mask(e_all)
    d, x, t, e = df[kept].reset_index(drop=True), x_all[kept], t_all[kept], e_all[kept]

    outcomes = {o: (d[o].to_numpy(dtype=float), d[o].notna().to_numpy()) for o in OUTCOMES}
    # the trimmed sample is kept fixed; each round refits every model on a resample of it
    cis = bootstrap(x, t, outcomes)
    effects = {}
    for outcome, (y_all, has) in outcomes.items():
        y = y_all[has]
        est = estimate(x[has], t[has], y, e[has])
        ci = cis[outcome]
        if outcome == "label":
            rr = est.mu1 / est.mu0
            ev = evalue(rr, ci["ratio"])
            scale = {"risk_ratio": rr, "risk_ratio_ci": ci["ratio"]}
        else:
            ci.pop("ratio")  # a ratio of mean scores means nothing here
            sd = float(np.std(y))
            d_point = est.aipw_ate / sd
            d_ci = [v / sd for v in ci["aipw_ate"]]
            rr = rr_from_smd(d_point)
            ev = evalue(rr, sorted([rr_from_smd(v) for v in d_ci]))
            scale = {"standardized_difference": d_point, "standardized_difference_ci": d_ci,
                     "approx_risk_ratio": rr, "outcome_sd": sd}
        effects[outcome] = {**vars(est), "ci": ci, "evalue": ev, **scale,
                            "description": OUTCOMES[outcome]}

    has_m = d.review_score.notna().to_numpy()
    m_args = (x[has_m], t[has_m], d.review_score.to_numpy(dtype=float)[has_m],
              d.label.to_numpy(dtype=float)[has_m])
    med = {**mediation(*m_args), "ci": mediation_bootstrap(*m_args),
           "customers": int(has_m.sum())}

    balance = balance_table(d, t, e)
    summary = {
        "customers_with_treatment": len(df), "late": int(t_all.sum()),
        "late_rate": float(t_all.mean()), "kept_after_trim": int(kept.sum()),
        "trimmed": int((~kept).sum()), "trimmed_late": int(t_all[~kept].sum()),
        "trim": _cfg()["trim"], "bootstrap": _cfg()["bootstrap"],
        "max_abs_smd_before": float(balance.before.max()),
        "max_abs_smd_after": float(balance.after.max()),
        "confounders": {"numeric": _cfg()["numeric"], "categorical": _cfg()["categorical"]},
    }
    return CausalResult(df, e_all, kept, balance, effects, med, summary)
