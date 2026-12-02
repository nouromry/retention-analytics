-- Revenue orders only, numbered per person in two ways:
--   order_number     counts every order;
--   purchase_number  counts purchase days. Olist can split one checkout into several orders,
--                    and coming back the same day is not retention, so all the orders of one
--                    person on one day are a single purchase.
with revenue_orders as (
    select
        order_id,
        customer_unique_id,
        purchased_at,
        purchased_at::date as purchase_date
    from {{ ref('int_orders_enriched') }}
    where is_revenue_order
),

purchase_days as (
    select
        customer_unique_id,
        purchase_date,
        lag(purchase_date) over (
            partition by customer_unique_id
            order by purchase_date
        ) as previous_purchase_date
    from revenue_orders
    group by customer_unique_id, purchase_date
)

select
    o.order_id,
    o.customer_unique_id,
    o.purchased_at,
    o.purchase_date,
    -- 283 orders have exactly the same time as the person's previous one: order_id breaks ties
    row_number() over (
        partition by o.customer_unique_id
        order by o.purchased_at, o.order_id
    ) as order_number,
    lag(o.purchased_at) over (
        partition by o.customer_unique_id
        order by o.purchased_at, o.order_id
    ) as previous_purchased_at,
    dense_rank() over (
        partition by o.customer_unique_id
        order by o.purchase_date
    ) as purchase_number,
    d.previous_purchase_date
from revenue_orders as o
inner join purchase_days as d
    on
        o.customer_unique_id = d.customer_unique_id
        and o.purchase_date = d.purchase_date
