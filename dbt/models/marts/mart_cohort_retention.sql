-- One row per cohort and month since the first purchase.
-- Cohort = month of the first purchase (a purchase = one customer on one calendar day). Only
-- cohorts that start inside the analysis window, and only the months that the window has seen:
-- a later month would look like zero retention when it simply hasn't happened yet.
with purchases as (
    select
        customer_unique_id,
        purchase_date,
        purchase_number,
        sum(order_value) as revenue
    from {{ ref('fct_orders') }}
    where
        is_revenue_order
        and purchase_date <= date '{{ var("analysis_end") }}'
    group by customer_unique_id, purchase_date, purchase_number
),

cohort_customers as (
    select
        customer_unique_id,
        date_trunc('month', purchase_date)::date as cohort_month
    from purchases
    where
        purchase_number = 1
        and {{ in_analysis_window('purchase_date') }}
),

cohorts as (
    select
        cohort_month,
        count(*) as cohort_size
    from cohort_customers
    group by cohort_month
),

-- every month from the cohort's first to the last month of the window, also months without sales
grid as (
    select
        cohort_month,
        cohort_size,
        unnest(generate_series(
            0,
            date_diff('month', cohort_month, date_trunc('month', date '{{ var("analysis_end") }}'))
        )) as months_since_first
    from cohorts
),

monthly as (
    select
        c.cohort_month,
        date_diff('month', c.cohort_month, date_trunc('month', p.purchase_date)) as months_since_first,
        -- came back: a purchase after the first purchase day
        count(distinct c.customer_unique_id) filter (where p.purchase_number > 1) as active_customers,
        -- the month of their second purchase
        count(distinct c.customer_unique_id) filter (where p.purchase_number = 2) as new_repeaters,
        sum(p.revenue) as revenue
    from cohort_customers as c
    inner join purchases as p on c.customer_unique_id = p.customer_unique_id
    group by c.cohort_month, months_since_first
),

joined as (
    select
        g.cohort_month,
        g.months_since_first,
        (g.cohort_month + to_months(g.months_since_first))::date as calendar_month,
        g.cohort_size,
        coalesce(m.active_customers, 0) as active_customers,
        coalesce(m.new_repeaters, 0) as new_repeaters,
        coalesce(m.revenue, 0) as revenue
    from grid as g
    left join monthly as m
        on
            g.cohort_month = m.cohort_month
            and g.months_since_first = m.months_since_first
)

select
    cohort_month,
    months_since_first,
    calendar_month,
    -- false only when analysis_end is not the last day of a month: then that month is partial
    last_day(calendar_month) <= date '{{ var("analysis_end") }}' as is_complete,
    cohort_size,
    active_customers,
    active_customers / cohort_size as retention_rate,
    sum(new_repeaters) over cumulative / cohort_size as cumulative_repeat_rate,
    revenue,
    round(sum(revenue) over cumulative / cohort_size, 2) as cumulative_revenue_per_customer
from joined
window cumulative as (
    partition by cohort_month
    order by months_since_first
    rows between unbounded preceding and current row
)
