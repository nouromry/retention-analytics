-- One row per payment; an order can be split over several payments.
select
    trim(order_id) as order_id,
    try_cast(payment_sequential as integer) as payment_sequential,
    {{ clean_text('payment_type') }} as payment_type,
    try_cast(payment_installments as integer) as payment_installments,
    try_cast(payment_value as decimal(12, 2)) as payment_value
from {{ source('raw', 'order_payments') }}
qualify row_number() over (
    partition by trim(order_id), try_cast(payment_sequential as integer)
    order by _loaded_at desc, payment_value desc, payment_type asc
) = 1
