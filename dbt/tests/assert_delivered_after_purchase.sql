select
    order_id,
    purchased_at,
    delivered_at
from {{ ref('fct_orders') }}
where
    not has_date_issue
    and delivered_at < purchased_at
