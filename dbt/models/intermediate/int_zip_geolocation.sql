-- One row per zip prefix: the centre of its points and its most common city and state.
select
    zip_code_prefix,
    avg(lat) as lat,
    avg(lng) as lng,
    mode(city order by city) as city,
    mode(state order by state) as state,
    count(*) as n_points
from {{ ref('stg_geolocation') }}
group by zip_code_prefix
