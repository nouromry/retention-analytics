-- One row per item, with the date, status and flags of its order.
select
    i.order_id || '-' || i.order_item_id as order_item_key,
    i.order_id,
    i.order_item_id,
    i.product_id,
    i.seller_id,
    o.customer_unique_id,
    o.purchase_date,
    o.purchase_month,
    o.order_status,
    o.is_revenue_order,
    o.is_in_analysis_window,
    i.shipping_limit_at,
    i.price,
    i.freight_value,
    i.price + i.freight_value as item_value
from {{ ref('stg_order_items') }} as i
left join {{ ref('fct_orders') }} as o using (order_id)
