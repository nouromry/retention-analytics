-- One row per customer whose first purchase is inside the analysis window: recency, frequency and
-- monetary value as of the as_of_date var, and the segment from the seed rfm_segment_map.
with purchases as (
    select
        customer_unique_id,
        purchase_date,
        sum(order_value) as revenue
    from {{ ref('fct_orders') }}
    where
        is_revenue_order
        and purchase_date <= date '{{ var("analysis_end") }}'
    group by customer_unique_id, purchase_date
),

customers as (
    select
        customer_unique_id,
        min(purchase_date) as first_purchase_date,
        max(purchase_date) as last_purchase_date,
        count(*) as frequency,
        sum(revenue) as monetary
    from purchases
    group by customer_unique_id
    having {{ in_analysis_window('min(purchase_date)') }}
),

scored as (
    select
        *,
        date '{{ var("as_of_date") }}' - last_purchase_date as recency_days,
        -- Quintiles, 5 = best. Ties (many customers bought on the same day) are split by id, so the
        -- groups keep the same size and the result does not change from run to run.
        ntile(5) over (order by last_purchase_date asc, customer_unique_id asc) as r_score,
        ntile(5) over (order by monetary asc, customer_unique_id asc) as m_score,
        -- about 98% buy on one day only, so frequency quintiles would mean nothing
        case
            when frequency = 1 then '1'
            when frequency = 2 then '2'
            else '3+'
        end as f_tier
    from customers
)

select
    s.customer_unique_id,
    s.first_purchase_date,
    s.last_purchase_date,
    date_trunc('month', s.first_purchase_date)::date as cohort_month,
    s.recency_days,
    s.frequency,
    s.monetary,
    s.r_score,
    s.f_tier,
    s.m_score,
    s.frequency > 1 as is_repeat_customer,
    m.segment
from scored as s
left join {{ ref('rfm_segment_map') }} as m
    on
        s.r_score = m.r_score
        and s.f_tier = m.f_tier
        and s.m_score = m.m_score
