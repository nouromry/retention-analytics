-- One row per seller.
select
    s.seller_id,
    s.zip_code_prefix,
    s.city,
    s.state,
    g.lat,
    g.lng
from {{ ref('stg_sellers') }} as s
left join {{ ref('int_zip_geolocation') }} as g using (zip_code_prefix)
