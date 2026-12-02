select distinct orders.customer_unique_id
from {{ ref('fct_orders') }} as orders
left join {{ ref('dim_customers') }} as customers
    on orders.customer_unique_id = customers.customer_unique_id
where
    orders.is_revenue_order
    and orders.is_in_analysis_window
    and customers.cohort_month is null
