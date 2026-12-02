-- One review per order: the latest answered.
select
    order_id,
    review_id,
    review_score,
    has_comment,
    created_at,
    answered_at
from {{ ref('stg_order_reviews') }}
qualify row_number() over (
    partition by order_id
    order by answered_at desc nulls last, created_at desc nulls last, review_id asc
) = 1
