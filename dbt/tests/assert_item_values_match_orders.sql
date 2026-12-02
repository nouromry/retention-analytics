with items as (
    select
        order_id,
        sum(item_value) as items_total
    from {{ ref('fct_order_items') }}
    group by order_id
)

select
    order_id,
    items.items_total,
    orders.order_value
from {{ ref('fct_orders') }} as orders
full outer join items using (order_id)
-- an order without items is worth 0; an item without an order has no order_value and fails
where coalesce(items.items_total, 0) is distinct from orders.order_value
