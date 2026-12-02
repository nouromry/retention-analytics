with customers as (
    select sum(n_orders) as n_orders
    from {{ ref('dim_customers') }}
),

orders as (
    select count(*) as n_orders
    from {{ ref('fct_orders') }}
    where is_revenue_order
)

select
    customers.n_orders as customers_n_orders,
    orders.n_orders as revenue_orders
from customers
cross join orders
where customers.n_orders is distinct from orders.n_orders
