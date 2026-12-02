with monthly as (
    select
        month_start,
        revenue
    from {{ ref('metrics_monthly') }}
),

orders as (
    select
        purchase_month as month_start,
        sum(order_value) as revenue
    from {{ ref('fct_orders') }}
    where is_revenue_order
    group by purchase_month
)

select
    month_start,
    monthly.revenue as metrics_revenue,
    orders.revenue as orders_revenue
from monthly
full outer join orders using (month_start)
where coalesce(monthly.revenue, 0) <> coalesce(orders.revenue, 0)
