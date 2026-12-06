-- One row per RFM segment: how many customers, how much revenue, and what to do about them.
with per_segment as (
    select
        segment,
        count(*) as n_customers,
        sum(monetary) as revenue,
        avg(r_score) as avg_r_score,
        avg(frequency) as avg_frequency,
        avg(monetary) as avg_monetary,
        avg(recency_days) as avg_recency_days
    from {{ ref('mart_customer_rfm') }}
    group by segment
)

select
    a.segment_order,
    a.segment,
    a.definition,
    a.action,
    coalesce(p.n_customers, 0) as n_customers,
    coalesce(p.n_customers / sum(p.n_customers) over (), 0) as pct_customers,
    coalesce(p.revenue, 0) as revenue,
    coalesce(p.revenue / sum(p.revenue) over (), 0) as pct_revenue,
    round(p.avg_r_score, 2) as avg_r_score,
    round(p.avg_frequency, 3) as avg_frequency,
    round(p.avg_monetary, 2) as avg_monetary,
    round(p.avg_recency_days, 1) as avg_recency_days
from {{ ref('rfm_segment_actions') }} as a
left join per_segment as p on a.segment = p.segment
