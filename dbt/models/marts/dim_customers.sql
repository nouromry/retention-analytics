-- One row per person (customer_unique_id), over their whole history, not only the
-- analysis window.
with latest_address as (
    -- every status counts here: a canceled order still tells us where the person lives
    select
        c.customer_unique_id,
        c.zip_code_prefix,
        c.city,
        c.state
    from {{ ref('stg_customers') }} as c
    left join {{ ref('stg_orders') }} as o using (customer_id)
    qualify row_number() over (
        partition by c.customer_unique_id
        order by o.purchased_at desc nulls last, o.order_id asc, c.customer_id asc
    ) = 1
),

revenue_orders as (
    select
        customer_unique_id,
        count(*) as n_orders,
        count(distinct purchase_date) as n_purchases,
        min(purchased_at) as first_order_at,
        max(purchased_at) as last_order_at,
        date_trunc('month', min(purchased_at))::date as cohort_month,
        sum(order_value) as lifetime_value,
        round(avg(order_value), 2) as avg_order_value,
        round(avg(review_score), 2) as avg_review_score,
        count(*) filter (where is_late) as n_late_deliveries
    from {{ ref('fct_orders') }}
    where is_revenue_order
    group by customer_unique_id
)

select
    a.customer_unique_id,
    a.zip_code_prefix,
    a.city,
    a.state,
    g.lat,
    g.lng,
    coalesce(r.n_orders, 0) as n_orders,
    coalesce(r.n_purchases, 0) as n_purchases,
    r.first_order_at,
    r.last_order_at,
    r.cohort_month,
    coalesce(r.lifetime_value, 0) as lifetime_value,
    r.avg_order_value,
    r.avg_review_score,
    coalesce(r.n_late_deliveries, 0) as n_late_deliveries,
    coalesce(r.n_purchases, 0) > 1 as is_repeat_customer
from latest_address as a
left join revenue_orders as r using (customer_unique_id)
left join {{ ref('int_zip_geolocation') }} as g using (zip_code_prefix)
