-- Many points per zip prefix, no key. int_zip_geolocation reduces them to one row per zip.
with typed as (
    select
        {{ clean_zip('geolocation_zip_code_prefix') }} as zip_code_prefix,
        try_cast(geolocation_lat as double) as lat,
        try_cast(geolocation_lng as double) as lng,
        -- this file spells cities with and without accents; customers never uses accents
        strip_accents({{ clean_text('geolocation_city') }}) as city,
        upper({{ clean_text('geolocation_state') }}) as state
    from {{ source('raw', 'geolocation') }}
)

select *
from typed
-- Brazil's bounding box, set in dbt_project.yml
where
    lat between {{ var('brazil_lat_min') }} and {{ var('brazil_lat_max') }}
    and lng between {{ var('brazil_lng_min') }} and {{ var('brazil_lng_max') }}
