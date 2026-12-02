-- One row per day, from January 1 of the first year with orders to December 31 of the last.
with bounds as (
    select
        date_trunc('year', min(purchased_at)) as first_day,
        date_trunc('year', max(purchased_at)) + interval 1 year - interval 1 day as last_day
    from {{ ref('stg_orders') }}
),

days as (
    select unnest(generate_series(first_day, last_day, interval 1 day))::date as date_day
    from bounds
)

select
    date_day,
    year(date_day) as year,
    quarter(date_day) as quarter,
    month(date_day) as month,
    strftime(date_day, '%Y-%m') as year_month,
    date_trunc('month', date_day)::date as month_start,
    date_trunc('week', date_day)::date as week_start,
    isodow(date_day) as day_of_week,
    dayname(date_day) as day_name,
    isodow(date_day) >= 6 as is_weekend,
    {{ in_analysis_window('date_day') }} as is_in_analysis_window
from days
