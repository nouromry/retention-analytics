-- One row per month of dim_date. Counts and sums are 0 in a month without orders; rates and
-- averages are NULL there, because a 0 would read as a real value.
with months as (
    select
        month_start,
        year_month,
        bool_and(is_in_analysis_window) as is_in_analysis_window
    from {{ ref('dim_date') }}
    group by month_start, year_month
),

all_orders as (
    select
        purchase_month as month_start,
        count(*) as all_orders,
        count(*) filter (where order_status = 'canceled') as canceled_orders
    from {{ ref('fct_orders') }}
    group by purchase_month
),

revenue_orders as (
    select
        purchase_month as month_start,
        count(*) as orders,
        sum(order_value) as revenue,
        sum(items_value) as items_revenue,
        count(distinct customer_unique_id) as active_customers,
        -- distinct: one purchase can be several orders
        count(distinct customer_unique_id) filter (where is_first_purchase) as new_customers,
        count(distinct customer_unique_id) filter (where not is_first_purchase) as returning_customers,
        count(distinct customer_unique_id || '-' || purchase_date) as purchases,
        count(distinct customer_unique_id || '-' || purchase_date)
        filter (where not is_first_purchase) as repeat_purchases,
        count(*) filter (where not is_first_order) as repeat_orders,
        count(*) filter (where is_late) as late_orders,
        count(is_late) as orders_with_delivery_metrics,
        avg(days_to_deliver) as avg_days_to_deliver,
        avg(review_score) as avg_review_score
    from {{ ref('fct_orders') }}
    where is_revenue_order
    group by purchase_month
)

select
    m.month_start,
    m.year_month,
    m.is_in_analysis_window,

    -- revenue orders
    coalesce(r.orders, 0) as orders,
    coalesce(r.revenue, 0) as revenue,
    coalesce(r.items_revenue, 0) as items_revenue,
    coalesce(r.active_customers, 0) as active_customers,
    coalesce(r.new_customers, 0) as new_customers,
    coalesce(r.returning_customers, 0) as returning_customers,
    round(r.revenue / r.orders, 2) as avg_order_value,
    round(r.repeat_orders / r.orders, 4) as repeat_order_share,
    round(r.repeat_purchases / r.purchases, 4) as repeat_purchase_share,
    round(r.late_orders / nullif(r.orders_with_delivery_metrics, 0), 4) as late_delivery_rate,
    round(r.avg_days_to_deliver, 2) as avg_days_to_deliver,
    round(r.avg_review_score, 2) as avg_review_score,

    -- all orders
    coalesce(a.all_orders, 0) as all_orders,
    coalesce(a.canceled_orders, 0) as canceled_orders,
    round(a.canceled_orders / a.all_orders, 4) as cancel_rate
from months as m
left join revenue_orders as r using (month_start)
left join all_orders as a using (month_start)
