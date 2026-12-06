-- A cohort is the customers whose first purchase is in that month. dim_customers knows it too.
with cohorts as (
    select
        cohort_month,
        cohort_size
    from {{ ref('mart_cohort_retention') }}
    where months_since_first = 0
),

customers as (
    select
        cohort_month,
        count(*) as n_customers
    from {{ ref('dim_customers') }}
    where {{ in_analysis_window('first_order_at::date') }}
    group by cohort_month
)

select
    cohort_month,
    cohorts.cohort_size,
    customers.n_customers
from cohorts
full outer join customers using (cohort_month)
where cohorts.cohort_size is distinct from customers.n_customers
