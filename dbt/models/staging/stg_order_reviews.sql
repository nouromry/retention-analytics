-- The grain is review_id + order_id: one review_id can belong to several orders, so
-- deduplicating on review_id alone would throw real reviews away.
with typed as (
    select
        trim(review_id) as review_id,
        trim(order_id) as order_id,
        try_cast(review_score as integer) as review_score,
        nullif(trim(review_comment_title), '') as comment_title,
        nullif(trim(review_comment_message), '') as comment_message,
        {{ parse_ts('review_creation_date') }} as created_at,
        {{ parse_ts('review_answer_timestamp') }} as answered_at
    from {{ source('raw', 'order_reviews') }}
)

select
    *,
    (comment_title is not null or comment_message is not null) as has_comment
from typed
where review_score between 1 and 5
qualify row_number() over (
    partition by review_id, order_id
    order by answered_at desc nulls last, created_at desc nulls last, review_score asc
) = 1
