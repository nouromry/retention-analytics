-- Every customer whose first purchase is in the window is scored, and nobody else.
with window_customers as (
    select customer_unique_id
    from {{ ref('dim_customers') }}
    where {{ in_analysis_window('first_order_at::date') }}
)

select
    coalesce(rfm.customer_unique_id, customers.customer_unique_id) as customer_unique_id,
    rfm.customer_unique_id is null as missing_from_rfm
from {{ ref('mart_customer_rfm') }} as rfm
full outer join window_customers as customers
    on rfm.customer_unique_id = customers.customer_unique_id
where rfm.customer_unique_id is null or customers.customer_unique_id is null
