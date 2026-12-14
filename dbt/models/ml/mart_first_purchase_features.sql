-- One row per customer: what their FIRST purchase was like (a purchase = one customer on one
-- calendar day, possibly several orders). Input of the return-propensity model.
--
-- Only orders of the first purchase day are used: nothing from a later purchase can leak in.
-- last_source_purchase_date records the latest purchase date that was read, and a test checks it
-- equals first_purchase_date. Delivery and review happen after that day by nature;
-- features_known_at says when they were known.
with first_orders as (
    select *
    from {{ ref('fct_orders') }}
    where is_revenue_order and purchase_number = 1
),

orders_agg as (
    select
        customer_unique_id,
        min(purchase_date) as first_purchase_date,
        max(purchase_date) as last_source_purchase_date,
        count(*) as n_orders,
        sum(order_value) as order_value,
        sum(n_items) as n_items,
        sum(freight_value) / nullif(sum(order_value), 0) as freight_share,
        -- from the largest order; on a tie, the earliest, then the smallest order id (a plain
        -- arg_max would pick either one, and the features would change from build to build)
        arg_min(main_payment_type, (-order_value, purchased_at, order_id)) as payment_type,
        max(max_installments) as installments,
        bool_or(used_voucher) as used_voucher,
        -- the delivery date promised at checkout, in days: known before anything can be late
        max(date_diff('day', purchased_at, estimated_delivery_at)) as promised_delivery_days,
        max(days_to_deliver) as days_to_deliver,
        max(days_late) as days_late,
        bool_or(is_late) as is_late,
        min(review_score) as review_score,
        bool_or(has_review_comment) as has_review_comment,
        arg_min(customer_state, (-order_value, purchased_at, order_id)) as customer_state,
        arg_min(customer_id, (-order_value, purchased_at, order_id)) as main_customer_id,
        greatest(max(delivered_at), max(review_answered_at)) as features_known_at
    from first_orders
    group by customer_unique_id
),

items as (
    select
        o.customer_unique_id,
        i.product_id,
        i.seller_id,
        count(distinct i.seller_id) over (partition by o.customer_unique_id) as n_sellers
    from first_orders as o
    inner join {{ ref('fct_order_items') }} as i on o.order_id = i.order_id
    -- the main item: the most expensive one
    qualify row_number() over (
        partition by o.customer_unique_id
        order by i.item_value desc, i.order_item_key asc
    ) = 1
)

select
    a.customer_unique_id,
    a.first_purchase_date,
    a.last_source_purchase_date,
    a.features_known_at,
    a.n_orders,
    a.order_value,
    a.n_items,
    a.freight_share,
    p.category as main_category,
    i.n_sellers,
    a.payment_type,
    a.installments,
    a.used_voucher,
    a.promised_delivery_days,
    a.days_to_deliver,
    a.days_late,
    a.is_late,
    a.review_score,
    a.has_review_comment,
    a.customer_state,
    round({{ haversine_km('cg.lat', 'cg.lng', 's.lat', 's.lng') }}, 1) as seller_distance_km,
    month(a.first_purchase_date) as purchase_month,
    isodow(a.first_purchase_date) as purchase_weekday
from orders_agg as a
left join items as i on a.customer_unique_id = i.customer_unique_id
left join {{ ref('dim_products') }} as p on i.product_id = p.product_id
left join {{ ref('dim_sellers') }} as s on i.seller_id = s.seller_id
-- the address of the first order, not the latest one
left join {{ ref('stg_customers') }} as c on a.main_customer_id = c.customer_id
left join {{ ref('int_zip_geolocation') }} as cg on c.zip_code_prefix = cg.zip_code_prefix
