"""Paths and the expected layout of the Olist dataset.

Every raw table is declared here once: the CSV it comes from, the exact columns we
expect, and the column(s) that should identify a row. The loader refuses files whose
columns don't match, and the profiler uses the keys to look for duplicates.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("RA_DATA_DIR", PROJECT_ROOT / "data"))
CSV_DIR = Path(os.environ.get("RA_CSV_DIR", DATA_DIR / "raw_csv"))
WAREHOUSE_PATH = Path(os.environ.get("RA_WAREHOUSE", DATA_DIR / "warehouse.duckdb"))
DOCS_DIR = PROJECT_ROOT / "docs"

KAGGLE_DATASET = "olistbr/brazilian-ecommerce"
RAW_SCHEMA = "raw"


@dataclass(frozen=True)
class RawTable:
    name: str                 # table name inside the raw schema
    file: str                 # CSV file name in the Kaggle dataset
    columns: tuple[str, ...]  # expected header, in order
    key: tuple[str, ...] = ()  # expected unique key (empty = none expected)


RAW_TABLES: tuple[RawTable, ...] = (
    RawTable(
        "customers",
        "olist_customers_dataset.csv",
        ("customer_id", "customer_unique_id", "customer_zip_code_prefix",
         "customer_city", "customer_state"),
        key=("customer_id",),
    ),
    RawTable(
        "geolocation",
        "olist_geolocation_dataset.csv",
        ("geolocation_zip_code_prefix", "geolocation_lat", "geolocation_lng",
         "geolocation_city", "geolocation_state"),
    ),
    RawTable(
        "order_items",
        "olist_order_items_dataset.csv",
        ("order_id", "order_item_id", "product_id", "seller_id",
         "shipping_limit_date", "price", "freight_value"),
        key=("order_id", "order_item_id"),
    ),
    RawTable(
        "order_payments",
        "olist_order_payments_dataset.csv",
        ("order_id", "payment_sequential", "payment_type",
         "payment_installments", "payment_value"),
        key=("order_id", "payment_sequential"),
    ),
    RawTable(
        "order_reviews",
        "olist_order_reviews_dataset.csv",
        ("review_id", "order_id", "review_score", "review_comment_title",
         "review_comment_message", "review_creation_date", "review_answer_timestamp"),
        key=("review_id",),
    ),
    RawTable(
        "orders",
        "olist_orders_dataset.csv",
        ("order_id", "customer_id", "order_status", "order_purchase_timestamp",
         "order_approved_at", "order_delivered_carrier_date",
         "order_delivered_customer_date", "order_estimated_delivery_date"),
        key=("order_id",),
    ),
    RawTable(
        "products",
        "olist_products_dataset.csv",
        # "lenght" is misspelled in the source file; raw keeps it as-is, staging renames it.
        ("product_id", "product_category_name", "product_name_lenght",
         "product_description_lenght", "product_photos_qty", "product_weight_g",
         "product_length_cm", "product_height_cm", "product_width_cm"),
        key=("product_id",),
    ),
    RawTable(
        "sellers",
        "olist_sellers_dataset.csv",
        ("seller_id", "seller_zip_code_prefix", "seller_city", "seller_state"),
        key=("seller_id",),
    ),
    RawTable(
        "category_translation",
        "product_category_name_translation.csv",
        ("product_category_name", "product_category_name_english"),
        key=("product_category_name",),
    ),
)

TABLES_BY_NAME = {t.name: t for t in RAW_TABLES}
