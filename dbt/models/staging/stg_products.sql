-- One row per product.
select
    trim(product_id) as product_id,
    {{ clean_text('product_category_name') }} as category_name_pt,
    -- the source file misspells "length" as "lenght"
    try_cast(product_name_lenght as integer) as name_length,
    try_cast(product_description_lenght as integer) as description_length,
    try_cast(product_photos_qty as integer) as photos_qty,
    nullif(try_cast(product_weight_g as integer), 0) as weight_g,  -- 0 g means unknown
    try_cast(product_length_cm as integer) as length_cm,
    try_cast(product_height_cm as integer) as height_cm,
    try_cast(product_width_cm as integer) as width_cm
from {{ source('raw', 'products') }}
qualify row_number() over (
    partition by trim(product_id)
    order by _loaded_at desc, product_category_name asc
) = 1
