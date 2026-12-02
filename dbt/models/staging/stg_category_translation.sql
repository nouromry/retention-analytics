-- Portuguese to English category names.
select
    {{ clean_text('product_category_name') }} as category_name_pt,
    {{ clean_text('product_category_name_english') }} as category_name_en
from {{ source('raw', 'category_translation') }}
qualify row_number() over (
    partition by {{ clean_text('product_category_name') }}
    order by _loaded_at desc, product_category_name_english asc
) = 1
