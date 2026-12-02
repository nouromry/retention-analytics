from pipelines import profile_raw as pr


def checks_by_name(warehouse):
    with pr.connect(warehouse) as con:
        df = pr.integrity_checks(con)
    return dict(zip(df["check"], df["failing_rows"], strict=True))


def test_planted_problems_are_found(warehouse):
    c = checks_by_name(warehouse)
    assert c["orders_without_items"] == 1           # o3
    assert c["orders_without_payment"] == 1         # o3
    assert c["products_untranslated_category"] == 1  # p2
    assert c["delivered_before_purchase"] == 1      # o2
    assert c["orders_unknown_customer"] == 0
    assert c["items_unknown_product"] == 0
    assert c["reviews_score_out_of_range"] == 0


def test_duplicate_review_id_found(warehouse):
    with pr.connect(warehouse) as con:
        d = pr.key_duplicates(con).set_index("table")
    assert d.loc["order_reviews", "duplicated_keys"] == 1
    assert d.loc["order_reviews", "rows_involved"] == 2
    assert d.loc["orders", "duplicated_keys"] == 0


def test_repeat_customers_use_unique_id(warehouse):
    with pr.connect(warehouse) as con:
        f = pr.business_facts(con)
    assert f["unique_customers"] == 3   # u1, u2, u4 (5 customer_ids)
    # The raw profile counts orders, so u4's split checkout is a repeat here. The marts count
    # purchase days instead, see test_dbt_models.py.
    assert f["repeat_customers"] == 2   # u1, u4
    assert f["repeat_rate_pct"] == 66.67


def test_null_profile(warehouse):
    with pr.connect(warehouse) as con:
        p = pr.column_profile(con, pr.RAW_TABLES[5]).set_index("column")  # orders
    assert p.loc["order_approved_at", "nulls"] == 1
    assert p.loc["order_id", "nulls"] == 0


def test_report_written(tmp_path, warehouse):
    out = pr.write_report(warehouse, tmp_path / "raw_profile.md")
    text = out.read_text(encoding="utf-8")
    assert "# Raw data profile" in text and "66.67%" in text
    assert "### raw.order_reviews" in text
