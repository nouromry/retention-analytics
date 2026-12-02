select
    order_id,
    customer_unique_id,
    purchase_number,
    order_number
from {{ ref('fct_orders') }}
where
    purchase_number > order_number
    -- both or neither: a revenue order has the two numbers, any other order has none
    or (purchase_number is null) <> (order_number is null)
