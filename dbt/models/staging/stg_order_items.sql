-- One row per item of an order.
select
    trim(order_id) as order_id,
    try_cast(order_item_id as integer) as order_item_id,
    trim(product_id) as product_id,
    trim(seller_id) as seller_id,
    {{ parse_ts('shipping_limit_date') }} as shipping_limit_at,
    try_cast(price as decimal(12, 2)) as price,
    try_cast(freight_value as decimal(12, 2)) as freight_value
from {{ source('raw', 'order_items') }}
qualify row_number() over (
    partition by trim(order_id), try_cast(order_item_id as integer)
    order by _loaded_at desc, shipping_limit_date desc, product_id asc
) = 1
