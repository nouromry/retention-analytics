# Raw data profile

_Generated 2026-12-02 11:05 by `python -m pipelines.profile_raw`._

## Key facts

- Orders from **2016-09-04 21:15:19** to **2018-10-17 17:30:18**

- **96,096** unique customers (`customer_unique_id`); **2,997** ordered more than once (**3.12%** repeat rate)

- `customer_id` is created per order, so retention analysis must use `customer_unique_id`.

## Tables

| table | rows | columns | source_file |
|---|---|---|---|
| customers | 99,441 | 5 | olist_customers_dataset.csv |
| geolocation | 1,000,163 | 5 | olist_geolocation_dataset.csv |
| order_items | 112,650 | 7 | olist_order_items_dataset.csv |
| order_payments | 103,886 | 5 | olist_order_payments_dataset.csv |
| order_reviews | 99,224 | 7 | olist_order_reviews_dataset.csv |
| orders | 99,441 | 8 | olist_orders_dataset.csv |
| products | 32,951 | 9 | olist_products_dataset.csv |
| sellers | 3,095 | 4 | olist_sellers_dataset.csv |
| category_translation | 71 | 2 | product_category_name_translation.csv |

## Order status

| order_status | orders |
|---|---|
| delivered | 96,478 |
| shipped | 1,107 |
| canceled | 625 |
| unavailable | 609 |
| invoiced | 314 |
| processing | 301 |
| created | 5 |
| approved | 2 |

## Duplicate keys

| table | key | duplicated_keys | rows_involved |
|---|---|---|---|
| customers | customer_id | 0 | 0 |
| order_items | order_id + order_item_id | 0 | 0 |
| order_payments | order_id + payment_sequential | 0 | 0 |
| order_reviews | review_id | 789 | 1,603 |
| orders | order_id | 0 | 0 |
| products | product_id | 0 | 0 |
| sellers | seller_id | 0 | 0 |
| category_translation | product_category_name | 0 | 0 |

## Integrity checks

| check | failing_rows | description |
|---|---|---|
| orders_unknown_customer | 0 | Orders whose customer_id is not in customers |
| orders_without_items | 775 | Orders with no line in order_items |
| orders_without_payment | 1 | Orders with no line in order_payments |
| items_unknown_order | 0 | Order items whose order_id is not in orders |
| items_unknown_product | 0 | Order items whose product_id is not in products |
| items_unknown_seller | 0 | Order items whose seller_id is not in sellers |
| reviews_unknown_order | 0 | Reviews whose order_id is not in orders |
| products_untranslated_category | 13 | Products whose category has no English translation (category not null) |
| orders_bad_purchase_ts | 0 | Orders whose purchase timestamp is missing or can't be parsed |
| delivered_before_purchase | 0 | Orders delivered to the customer before they were purchased |
| delivered_status_no_date | 8 | Orders with status 'delivered' but no customer delivery date |
| items_non_positive_price | 0 | Order items with price <= 0 or unparseable |
| payments_bad_value | 0 | Payments with a negative or unparseable value |
| reviews_score_out_of_range | 0 | Reviews with a score outside 1-5 |

**4 of 14 checks found problems** - each one becomes a cleaning rule in dbt staging or a test in Phase 3.

## Columns

### raw.customers

| column | nulls | null_pct | distinct | min_len | max_len |
|---|---|---|---|---|---|
| customer_id | 0 | 0.0 | 99,441 | 32 | 32 |
| customer_unique_id | 0 | 0.0 | 96,096 | 32 | 32 |
| customer_zip_code_prefix | 0 | 0.0 | 14,994 | 5 | 5 |
| customer_city | 0 | 0.0 | 4,119 | 3 | 32 |
| customer_state | 0 | 0.0 | 27 | 2 | 2 |

### raw.geolocation

| column | nulls | null_pct | distinct | min_len | max_len |
|---|---|---|---|---|---|
| geolocation_zip_code_prefix | 0 | 0.0 | 19,015 | 5 | 5 |
| geolocation_lat | 0 | 0.0 | 717,372 | 7 | 23 |
| geolocation_lng | 0 | 0.0 | 717,615 | 7 | 19 |
| geolocation_city | 0 | 0.0 | 8,011 | 2 | 38 |
| geolocation_state | 0 | 0.0 | 27 | 2 | 2 |

### raw.order_items

| column | nulls | null_pct | distinct | min_len | max_len |
|---|---|---|---|---|---|
| order_id | 0 | 0.0 | 98,666 | 32 | 32 |
| order_item_id | 0 | 0.0 | 21 | 1 | 2 |
| product_id | 0 | 0.0 | 32,951 | 32 | 32 |
| seller_id | 0 | 0.0 | 3,095 | 32 | 32 |
| shipping_limit_date | 0 | 0.0 | 93,318 | 19 | 19 |
| price | 0 | 0.0 | 5,968 | 4 | 7 |
| freight_value | 0 | 0.0 | 6,999 | 4 | 6 |

### raw.order_payments

| column | nulls | null_pct | distinct | min_len | max_len |
|---|---|---|---|---|---|
| order_id | 0 | 0.0 | 99,440 | 32 | 32 |
| payment_sequential | 0 | 0.0 | 29 | 1 | 2 |
| payment_type | 0 | 0.0 | 5 | 6 | 11 |
| payment_installments | 0 | 0.0 | 24 | 1 | 2 |
| payment_value | 0 | 0.0 | 29,077 | 4 | 8 |

### raw.order_reviews

| column | nulls | null_pct | distinct | min_len | max_len |
|---|---|---|---|---|---|
| review_id | 0 | 0.0 | 98,410 | 32 | 32 |
| order_id | 0 | 0.0 | 98,673 | 32 | 32 |
| review_score | 0 | 0.0 | 5 | 1 | 1 |
| review_comment_title | 87,658 | 88.34 | 4,527 | 1 | 26 |
| review_comment_message | 58,256 | 58.71 | 36,159 | 1 | 208 |
| review_creation_date | 0 | 0.0 | 636 | 19 | 19 |
| review_answer_timestamp | 0 | 0.0 | 98,248 | 19 | 19 |

### raw.orders

| column | nulls | null_pct | distinct | min_len | max_len |
|---|---|---|---|---|---|
| order_id | 0 | 0.0 | 99,441 | 32 | 32 |
| customer_id | 0 | 0.0 | 99,441 | 32 | 32 |
| order_status | 0 | 0.0 | 8 | 7 | 11 |
| order_purchase_timestamp | 0 | 0.0 | 98,875 | 19 | 19 |
| order_approved_at | 160 | 0.16 | 90,733 | 19 | 19 |
| order_delivered_carrier_date | 1,783 | 1.79 | 81,018 | 19 | 19 |
| order_delivered_customer_date | 2,965 | 2.98 | 95,664 | 19 | 19 |
| order_estimated_delivery_date | 0 | 0.0 | 459 | 19 | 19 |

### raw.products

| column | nulls | null_pct | distinct | min_len | max_len |
|---|---|---|---|---|---|
| product_id | 0 | 0.0 | 32,951 | 32 | 32 |
| product_category_name | 610 | 1.85 | 73 | 3 | 46 |
| product_name_lenght | 610 | 1.85 | 66 | 1 | 2 |
| product_description_lenght | 610 | 1.85 | 2,960 | 1 | 4 |
| product_photos_qty | 610 | 1.85 | 19 | 1 | 2 |
| product_weight_g | 2 | 0.01 | 2,204 | 1 | 5 |
| product_length_cm | 2 | 0.01 | 99 | 1 | 3 |
| product_height_cm | 2 | 0.01 | 102 | 1 | 3 |
| product_width_cm | 2 | 0.01 | 95 | 1 | 3 |

### raw.sellers

| column | nulls | null_pct | distinct | min_len | max_len |
|---|---|---|---|---|---|
| seller_id | 0 | 0.0 | 3,095 | 32 | 32 |
| seller_zip_code_prefix | 0 | 0.0 | 2,246 | 5 | 5 |
| seller_city | 0 | 0.0 | 611 | 2 | 40 |
| seller_state | 0 | 0.0 | 23 | 2 | 2 |

### raw.category_translation
   
| column | nulls | null_pct | distinct | min_len | max_len |
|---|---|---|---|---|---|
| product_category_name | 0 | 0.0 | 71 | 3 | 46 |
| product_category_name_english | 0 | 0.0 | 71 | 3 | 39 |


