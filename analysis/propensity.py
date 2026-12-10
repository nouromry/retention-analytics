"""Return propensity: will a customer make a second purchase within 180 days of the first?

Features come only from the first purchase (marts.mart_first_purchase_features). The split is by
time: earlier cohorts train, the latest cohorts test. Two models: a scaled one-hot logistic
regression (baseline) and LightGBM. The imbalance (about 2% positives) is handled with class
weights; their probabilities are then too high by design, so they are corrected for the prior
(see `prior_correct`) before calibration is judged.
"""
from dataclasses import dataclass, field
from datetime import timedelta

import duckdb
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from analysis import analysis_window
from analysis.settings import settings

NUMERIC = ["order_value", "n_items", "freight_share", "n_sellers", "installments",
           "days_to_deliver", "days_late", "review_score", "seller_distance_km",
           "purchase_month", "purchase_weekday"]
BOOLEAN = ["used_voucher", "is_late", "has_review_comment"]
CATEGORICAL = ["main_category", "payment_type", "customer_state"]
FEATURES = NUMERIC + BOOLEAN + CATEGORICAL
# Known only after the purchase (delivery, review): a model that uses them can score a customer
# only once the order is delivered and reviewed.
AFTER_PURCHASE = ["days_to_deliver", "days_late", "is_late", "review_score", "has_review_comment"]

LGBM_GRID = [{"num_leaves": n, "min_child_samples": m} for n in (7, 15, 31) for m in (50, 200)]


def dataset(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Customers whose first purchase is in the window and at least label_days before its end,
    so the label is fully observed. label = second purchase within label_days."""
    w, days = analysis_window(), settings()["propensity"]["label_days"]
    df = con.execute(
        f"""
        WITH second AS (
            SELECT customer_unique_id, min(purchase_date) AS second_purchase_date
            FROM marts.fct_orders WHERE is_revenue_order AND purchase_number = 2
            GROUP BY customer_unique_id
        )
        SELECT f.customer_unique_id, f.first_purchase_date, f.last_source_purchase_date,
               f.features_known_at, s.second_purchase_date, {", ".join(FEATURES)}
        FROM marts.mart_first_purchase_features AS f
        LEFT JOIN second AS s USING (customer_unique_id)
        WHERE f.first_purchase_date BETWEEN $start AND $last_first
        ORDER BY f.first_purchase_date, f.customer_unique_id
        """,
        {"start": w.start, "last_first": w.end - timedelta(days=days)},
    ).df()
    for c in ("first_purchase_date", "last_source_purchase_date", "second_purchase_date"):
        df[c] = pd.to_datetime(df[c])
    gap = (df.second_purchase_date - df.first_purchase_date).dt.days
    df["label"] = gap.le(days).fillna(False).astype(int)
    return prepare(df)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in BOOLEAN:
        out[c] = out[c].astype("float")  # NULL stays NaN, the imputers handle it
    for c in NUMERIC:
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(float)
    for c in CATEGORICAL:
        out[c] = out[c].fillna("missing").astype(str)
    return out


@dataclass
class Split:
    train: pd.DataFrame
    test: pd.DataFrame
    test_start: pd.Timestamp
    dates: dict = field(default_factory=dict)


def time_split(df: pd.DataFrame, test_start=None) -> Split:
    """Earlier cohorts train, later cohorts test. No customer and no day is in both."""
    start = pd.Timestamp(test_start or settings()["propensity"]["test_start"])
    train = df[df.first_purchase_date < start].copy()
    test = df[df.first_purchase_date >= start].copy()
    dates = {
        "train_first_purchase_from": str(train.first_purchase_date.min().date()),
        "train_first_purchase_to": str(train.first_purchase_date.max().date()),
        "test_first_purchase_from": str(test.first_purchase_date.min().date()),
        "test_first_purchase_to": str(test.first_purchase_date.max().date()),
        "train_labels_known_by": str((train.first_purchase_date.max()
                                      + pd.Timedelta(days=settings()["propensity"]["label_days"]))
                                     .date()),
    }
    return Split(train, test, start, dates)


# ---------- models

def logistic_model(features: list[str] = FEATURES) -> Pipeline:
    num = [f for f in features if f in NUMERIC + BOOLEAN]
    cat = [f for f in features if f in CATEGORICAL]
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                              StandardScaler()), num),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50), cat),
    ])
    return Pipeline([("prep", pre), ("model", LogisticRegression(
        class_weight="balanced", max_iter=5000, C=1.0))])


def _lgbm_frame(df: pd.DataFrame, features: list[str], categories: dict) -> pd.DataFrame:
    x = df[features].copy()
    for c in features:
        if c in CATEGORICAL:
            x[c] = pd.Categorical(x[c], categories=categories[c])
    return x


@dataclass
class LgbmModel:
    """LightGBM with the categories it was trained on, so test data is encoded the same way."""
    model: LGBMClassifier
    features: list[str]
    categories: dict

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(_lgbm_frame(df, self.features, self.categories))[:, 1]

    def frame(self, df: pd.DataFrame) -> pd.DataFrame:
        return _lgbm_frame(df, self.features, self.categories)


def lgbm_model(params: dict, seed: int) -> LGBMClassifier:
    return LGBMClassifier(
        objective="binary", class_weight="balanced", learning_rate=0.03, n_estimators=300,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
        random_state=seed, deterministic=True, force_col_wise=True, n_jobs=1, verbose=-1,
        **params,
    )


def fit_lgbm(train: pd.DataFrame, features: list[str] = FEATURES, params: dict | None = None,
             seed: int | None = None) -> LgbmModel:
    seed = settings()["random_seed"] if seed is None else seed
    cats = {c: sorted(train[c].unique()) for c in features if c in CATEGORICAL}
    model = lgbm_model(params or {}, seed)
    model.fit(_lgbm_frame(train, features, cats), train.label)
    return LgbmModel(model, features, cats)


def tune_lgbm(train: pd.DataFrame, features: list[str] = FEATURES,
              folds: int | None = None) -> tuple[dict, pd.DataFrame]:
    """A small grid, scored by PR-AUC with time-series cross-validation on the training period:
    each fold trains on earlier customers and validates on the next ones."""
    folds = folds or settings()["propensity"]["cv_folds"]
    train = train.sort_values(["first_purchase_date", "customer_unique_id"])
    rows = []
    for params in LGBM_GRID:
        scores = []
        for fit_idx, val_idx in TimeSeriesSplit(n_splits=folds).split(train):
            fit, val = train.iloc[fit_idx], train.iloc[val_idx]
            if fit.label.nunique() < 2 or val.label.nunique() < 2:
                continue
            m = fit_lgbm(fit, features, params)
            scores.append(average_precision_score(val.label, m.predict_proba(val)))
        rows.append({**params, "cv_pr_auc": float(np.mean(scores)) if scores else np.nan})
    grid = pd.DataFrame(rows)
    best = grid.loc[grid.cv_pr_auc.idxmax()] if grid.cv_pr_auc.notna().any() else grid.iloc[0]
    return {k: int(best[k]) for k in LGBM_GRID[0]}, grid


# ---------- evaluation

def prior_correct(p: np.ndarray, train_base_rate: float) -> np.ndarray:
    """Undo the 'balanced' class weights: they multiply the odds by n_negative / n_positive."""
    p = np.clip(p, 1e-9, 1 - 1e-9)
    odds = p / (1 - p) * train_base_rate / (1 - train_base_rate)
    return odds / (1 + odds)


def lift_table(y: np.ndarray, score: np.ndarray, shares=(0.1, 0.2)) -> dict:
    order = np.argsort(-score, kind="stable")
    y_sorted, base = np.asarray(y)[order], np.mean(y)
    out = {}
    for s in shares:
        k = max(1, int(round(len(y) * s)))
        rate = y_sorted[:k].mean()
        out[f"top{int(s * 100)}"] = {"customers": k, "return_rate": float(rate),
                                     "lift": float(rate / base) if base else np.nan,
                                     "capture": float(y_sorted[:k].sum() / y.sum())
                                     if y.sum() else np.nan}
    return out


def bootstrap(y: np.ndarray, score: np.ndarray, n: int = 300, seed: int | None = None) -> dict:
    """95% intervals of PR-AUC, ROC-AUC and top-10% lift, resampling test customers."""
    rng = np.random.default_rng(settings()["random_seed"] if seed is None else seed)
    y, score = np.asarray(y), np.asarray(score)
    rows = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            rows.append((average_precision_score(y[i], score[i]) / y[i].mean(),
                         roc_auc_score(y[i], score[i]),
                         lift_table(y[i], score[i], (0.1,))["top10"]["lift"]))
    a = np.array(rows)
    names = ["pr_auc_over_base", "roc_auc", "top10_lift"]
    return {k: [float(np.percentile(a[:, j], 2.5)), float(np.percentile(a[:, j], 97.5))]
            for j, k in enumerate(names)} if len(a) else {}


def random_expectation(y: np.ndarray) -> dict:
    """What picking customers at random gives, exactly (no random draw)."""
    base = float(np.mean(y))
    return {"base_rate": base, "pr_auc": base, "pr_auc_over_base": 1.0, "roc_auc": 0.5,
            "top10": {"lift": 1.0, "capture": 0.1, "return_rate": base},
            "top20": {"lift": 1.0, "capture": 0.2, "return_rate": base}}


def evaluate(y: np.ndarray, raw: np.ndarray, train_base_rate: float,
             with_ci: bool = True) -> dict:
    y = np.asarray(y)
    p = prior_correct(raw, train_base_rate)
    base = float(y.mean())
    return {
        **({"ci95": bootstrap(y, raw)} if with_ci and 0 < y.sum() < len(y) else {}),
        "base_rate": base,
        "pr_auc": float(average_precision_score(y, raw)) if y.sum() else np.nan,
        "pr_auc_over_base": float(average_precision_score(y, raw) / base) if base else np.nan,
        "roc_auc": float(roc_auc_score(y, raw)) if 0 < y.sum() < len(y) else np.nan,
        "brier_raw": float(brier_score_loss(y, raw)),
        "brier": float(brier_score_loss(y, p)),
        "brier_base_rate_only": float(brier_score_loss(y, np.full(len(y), train_base_rate))),
        "mean_predicted": float(p.mean()),
        **lift_table(y, raw),
    }


def reliability(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Observed vs predicted rate per decile of the (prior-corrected) prediction."""
    d = pd.DataFrame({"y": y, "p": p})
    d["bin"] = pd.qcut(d.p.rank(method="first"), bins, labels=False)
    return d.groupby("bin").agg(predicted=("p", "mean"), observed=("y", "mean"),
                                customers=("y", "size")).reset_index()


@dataclass
class PropensityResult:
    split: Split
    logistic: Pipeline
    lgbm: LgbmModel
    lgbm_purchase_time: LgbmModel
    best_params: dict
    cv_grid: pd.DataFrame
    metrics: dict
    test_scores: pd.DataFrame


def run(con: duckdb.DuckDBPyConnection) -> PropensityResult:
    df = dataset(con)
    split = time_split(df)
    tr, te = split.train, split.test
    base_train = float(tr.label.mean())

    logistic = logistic_model().fit(tr[FEATURES], tr.label)
    params, grid = tune_lgbm(tr)
    lgbm = fit_lgbm(tr, FEATURES, params)
    at_purchase = [f for f in FEATURES if f not in AFTER_PURCHASE]
    lgbm_pt = fit_lgbm(tr, at_purchase, params)

    scores = {
        "logistic": logistic.predict_proba(te[FEATURES])[:, 1],
        "lightgbm": lgbm.predict_proba(te),
        "lightgbm_purchase_time": lgbm_pt.predict_proba(te),
    }
    metrics = {name: evaluate(te.label, s, base_train) for name, s in scores.items()}
    metrics["random_expected"] = random_expectation(te.label)
    back_early = (te.second_purchase_date < pd.to_datetime(te.features_known_at)) & te.label.eq(1)

    test_scores = te[["customer_unique_id", "first_purchase_date", "label"]].copy()
    test_scores["score_raw"] = scores["lightgbm"]
    test_scores["p_return_180d"] = prior_correct(scores["lightgbm"], base_train)
    test_scores["score_logistic"] = scores["logistic"]
    test_scores["score_decile"] = pd.qcut(test_scores.score_raw.rank(method="first"), 10,
                                          labels=False) + 1
    return PropensityResult(
        split=split, logistic=logistic, lgbm=lgbm, lgbm_purchase_time=lgbm_pt,
        best_params=params, cv_grid=grid,
        metrics={
            "population": {"customers": len(df), "train": len(tr), "test": len(te),
                           "train_base_rate": base_train, "test_base_rate": float(te.label.mean()),
                           "test_positives": int(te.label.sum()),
                           "test_positives_back_before_features_known": int(back_early.sum())},
            "split": split.dates, "features": FEATURES, "after_purchase_features": AFTER_PURCHASE,
            "lightgbm_params": params, "models": metrics,
        },
        test_scores=test_scores,
    )


def shap_values(result: PropensityResult, max_rows: int = 5000):
    """SHAP values (log-odds) of the LightGBM model on the test period."""
    import shap

    te = result.split.test
    sample = te.sample(min(max_rows, len(te)), random_state=settings()["random_seed"])
    x = result.lgbm.frame(sample)
    explainer = shap.TreeExplainer(result.lgbm.model)
    values = explainer(x)
    importance = pd.Series(np.abs(values.values).mean(axis=0), index=x.columns) \
        .sort_values(ascending=False)
    return values, importance


def write_scores(con: duckdb.DuckDBPyConnection, scores: pd.DataFrame) -> int:
    frame = scores[["customer_unique_id", "first_purchase_date", "p_return_180d", "score_raw",
                    "score_decile", "label"]].rename(columns={"label": "returned_within_180d"})
    con.register("propensity_frame", frame)
    con.execute("CREATE SCHEMA IF NOT EXISTS predictions")
    con.execute("CREATE OR REPLACE TABLE predictions.customer_return_propensity AS "
                "SELECT * FROM propensity_frame")
    con.unregister("propensity_frame")
    return con.execute("SELECT count(*) FROM predictions.customer_return_propensity").fetchone()[0]
