-- No feature may come from a later purchase. The mart records the latest purchase date it read;
-- it must be the first purchase date, which is checked here against fct_orders directly.
with first_purchase as (
    select
        customer_unique_id,
        min(purchase_date) as first_purchase_date
    from {{ ref('fct_orders') }}
    where is_revenue_order
    group by customer_unique_id
)

select
    f.customer_unique_id,
    f.first_purchase_date,
    f.last_source_purchase_date,
    p.first_purchase_date as first_purchase_in_fct_orders
from {{ ref('mart_first_purchase_features') }} as f
left join first_purchase as p on f.customer_unique_id = p.customer_unique_id
where
    f.last_source_purchase_date is distinct from f.first_purchase_date
    or f.first_purchase_date is distinct from p.first_purchase_date
