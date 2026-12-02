-- One row per seller.
select
    trim(seller_id) as seller_id,
    {{ clean_zip('seller_zip_code_prefix') }} as zip_code_prefix,
    strip_accents({{ clean_text('seller_city') }}) as city,
    upper({{ clean_text('seller_state') }}) as state
from {{ source('raw', 'sellers') }}
qualify row_number() over (
    partition by trim(seller_id)
    order by _loaded_at desc, seller_zip_code_prefix asc
) = 1
