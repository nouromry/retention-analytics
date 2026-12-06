"""The retention analysis on the fake Olist files, against numbers worked out by hand.

The two customers who bought something (conftest.py):
- u1: first purchase 2017-01-05 (o1, R$ 100.30), back on 2017-03-01 (o2, R$ 72.40), 55 days later;
- u4: two orders on 2017-05-10 (o4 + o5 = R$ 100.30), one purchase day, never back.
The analysis window ends 2018-07-31, so follow-up stops on 2018-08-01.
"""
import duckdb
import pytest

from analysis import cohorts, report, rfm, survival


@pytest.fixture(scope="module")
def con(dbt_warehouse):
    with duckdb.connect(str(dbt_warehouse), read_only=True) as connection:
        yield connection


@pytest.fixture(scope="module")
def cells(con):
    return cohorts.cohort_retention(con).set_index(["cohort_month", "months_since_first"])


# ---------- cohorts

def test_cohort_sizes(cells):
    sizes = cells.cohort_size.groupby(level=0).first()
    assert {str(k)[:7]: v for k, v in sizes.items()} == {"2017-01": 1, "2017-05": 1}


def test_cells_stop_at_the_end_of_the_window(cells):
    months = cells.reset_index().groupby("cohort_month").months_since_first.agg(["min", "max"])
    # January 2017 -> July 2018 is 18 months later, May 2017 -> July 2018 is 14
    assert months.to_numpy().tolist() == [[0, 18], [0, 14]]
    assert len(cells) == 19 + 15


def test_u1_is_retained_in_month_2(cells):
    u1 = cells.loc["2017-01-01"]
    assert u1.retention_rate[2] == 1.0
    assert u1.retention_rate.drop(2).eq(0).all()
    assert u1.cumulative_repeat_rate[[0, 1]].tolist() == [0, 0]
    assert u1.cumulative_repeat_rate[2:].eq(1).all()  # and stays there
    assert u1.revenue[[0, 2]].tolist() == [100.30, 72.40]
    assert u1.cumulative_revenue_per_customer[18] == pytest.approx(172.70)


def test_same_day_orders_are_not_retention(cells):
    u4 = cells.loc["2017-05-01"]
    assert u4.active_customers.eq(0).all() and u4.cumulative_repeat_rate.eq(0).all()
    assert u4.revenue[0] == pytest.approx(100.30)  # both orders of the first day


def test_weighted_repeat_curve(cells):
    curve = cohorts.weighted_repeat_curve(cells.reset_index()).set_index("months_since_first")
    assert curve.cumulative_repeat_rate[1] == 0
    assert curve.cumulative_repeat_rate[2] == 0.5    # 1 of 2 customers
    assert curve.cumulative_repeat_rate[18] == 1.0   # only u1's cohort is that old
    assert curve.n_cohorts[14] == 2 and curve.n_cohorts[15] == 1


# ---------- time to the second purchase

@pytest.fixture(scope="module")
def customers(con):
    return survival.first_purchases(con).set_index("customer_unique_id")


def test_durations_and_censoring(customers):
    assert customers.loc["u1", ["event", "duration_days"]].tolist() == [True, 55]
    # never came back: watched from 2017-05-10 to 2018-08-01
    assert customers.loc["u4", ["event", "duration_days"]].tolist() == [False, 448]
    assert customers.loc["u1", "followup_days"] == 573
    assert set(customers.index) == {"u1", "u4"}  # u2's only order was canceled


def test_first_purchase_groups(customers):
    assert customers.loc["u1", ["delivery", "review", "state"]].tolist() == ["on time", "4-5", "SP"]
    # o5 arrived two days after the promised date; nobody reviewed o4 or o5
    assert customers.loc["u4", ["delivery", "review"]].tolist() == ["late", "no review"]


def test_kaplan_meier(customers):
    km = survival.repeat_probability(survival.fit(customers), [30, 90]).set_index("days")
    assert km.repeat_probability[30] == 0       # nobody back before day 55
    assert km.repeat_probability[90] == 0.5     # u1 of the 2 customers still watched at day 55


def test_wilson_interval_matches_a_published_value():
    # Newcombe (1998), Statistics in Medicine 17: 81 of 263 -> 0.2553 to 0.3662
    lo, hi = survival.wilson_interval(81, 263)
    assert (round(lo, 4), round(hi, 4)) == (0.2553, 0.3662)
    lo, hi = survival.wilson_interval(0, 10)
    assert lo == pytest.approx(0, abs=1e-12) and 0 < hi < 0.31


def test_group_comparison_flags_small_groups(customers):
    table, p = survival.compare(customers.reset_index(), "delivery")
    assert table.too_small.all()  # one customer each, far under 500
    assert table.set_index("group").customers.to_dict() == {"late": 1, "on time": 1}
    assert 0 <= p <= 1


# ---------- RFM

def test_every_customer_gets_exactly_one_segment(con):
    rows = con.execute(
        """SELECT customer_unique_id, recency_days, frequency, monetary::DOUBLE, r_score, f_tier,
                  m_score, segment FROM marts.mart_customer_rfm ORDER BY 1"""
    ).fetchall()
    assert rows == [
        ("u1", 518, 2, 172.70, 1, "2", 2, "At risk"),     # last bought 2017-03-01
        ("u4", 448, 1, 100.30, 2, "1", 1, "Hibernating"),
    ]
    n_rules = con.execute("SELECT count(*) FROM seeds.rfm_segment_map").fetchone()[0]
    n_keys = con.execute(
        "SELECT count(DISTINCT (r_score, f_tier, m_score)) FROM seeds.rfm_segment_map"
    ).fetchone()[0]
    assert n_rules == n_keys == 5 * 3 * 5


def test_segment_summary(con):
    seg = rfm.segments(con).set_index("segment")
    assert len(seg) == 8 and seg.n_customers.sum() == 2
    assert seg.loc["At risk", "pct_revenue"] == pytest.approx(172.70 / 273.00)
    assert seg.action.str.len().gt(0).all()
    share = rfm.repeat_revenue_share(con)
    assert share["repeat_customers"] == 1
    assert share["repeat_revenue_share"] == pytest.approx(172.70 / 273.00)


# ---------- outputs

def test_charts_and_findings_are_written(con, tmp_path):
    r = report.run(con, tmp_path)
    for path in r.charts.values():
        assert path.parent == tmp_path / "img" and path.stat().st_size > 10_000
    assert {p.name for p in (tmp_path / "img").iterdir()} == set(report.CHARTS.values())

    text = (tmp_path / "findings_retention.md").read_text(encoding="utf-8")
    assert text.startswith("# Retention findings")
    assert 5 <= text.count("\n### ") <= 7
    assert "## Limits" in text and "Associations, not causes" in text
    assert "Of 2 customers" in text
