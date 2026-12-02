-- One row per customer_id. Olist creates a new customer_id for every order;
-- customer_unique_id is the real person.
select
    trim(customer_id) as customer_id,
    trim(customer_unique_id) as customer_unique_id,
    {{ clean_zip('customer_zip_code_prefix') }} as zip_code_prefix,
    {{ clean_text('customer_city') }} as city,
    upper({{ clean_text('customer_state') }}) as state
from {{ source('raw', 'customers') }}
qualify row_number() over (
    partition by trim(customer_id)
    order by _loaded_at desc, customer_unique_id asc, customer_zip_code_prefix asc
) = 1
