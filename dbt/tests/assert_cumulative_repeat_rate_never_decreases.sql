select
    cohort_month,
    months_since_first,
    cumulative_repeat_rate,
    previous_rate
from (
    select
        *,
        lag(cumulative_repeat_rate) over (
            partition by cohort_month order by months_since_first
        ) as previous_rate
    from {{ ref('mart_cohort_retention') }}
) as with_previous
where cumulative_repeat_rate < previous_rate
