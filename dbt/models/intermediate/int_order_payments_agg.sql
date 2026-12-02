-- One row per order that has payments.
select
    order_id,
    count(*) as n_payments,
    sum(payment_value) as payment_value,
    max(payment_installments) as max_installments,
    -- the type of the largest payment; on a tie, the first one made
    arg_max(payment_type, payment_value order by payment_sequential) as main_payment_type,
    coalesce(bool_or(payment_type = 'voucher'), false) as used_voucher
from {{ ref('stg_order_payments') }}
group by order_id
