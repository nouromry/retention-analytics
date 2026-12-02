-- One row per order, every status.
with typed as (
    select
        trim(order_id) as order_id,
        trim(customer_id) as customer_id,
        {{ clean_text('order_status') }} as order_status,
        {{ parse_ts('order_purchase_timestamp') }} as purchased_at,
        {{ parse_ts('order_approved_at') }} as approved_at,
        {{ parse_ts('order_delivered_carrier_date') }} as shipped_at,
        {{ parse_ts('order_delivered_customer_date') }} as delivered_at,
        {{ parse_ts('order_estimated_delivery_date') }} as estimated_delivery_at
    from {{ source('raw', 'orders') }}
    qualify row_number() over (
        partition by trim(order_id)
        order by _loaded_at desc, order_purchase_timestamp desc, customer_id asc
    ) = 1
)

select
    *,
    coalesce(order_status = 'delivered', false) as is_delivered,
    -- A missing date is only an issue when the status says the order was delivered,
    -- hence the coalesce around the comparisons.
    (
        coalesce(delivered_at < purchased_at, false)
        or coalesce(approved_at < purchased_at, false)
        or coalesce(order_status = 'delivered' and delivered_at is null, false)
    ) as has_date_issue
from typed
