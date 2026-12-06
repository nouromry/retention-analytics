-- One row per order, every status: the order, the person, and the basket, payment and
-- review in one place. The business rules (revenue order, late delivery) live here only.
with joined as (
    select
        o.order_id,
        o.customer_id,
        c.customer_unique_id,
        c.state as customer_state,
        o.order_status,
        o.purchased_at,
        o.approved_at,
        o.shipped_at,
        o.delivered_at,
        o.estimated_delivery_at,
        o.is_delivered,
        o.has_date_issue,

        coalesce(i.n_items, 0) as n_items,
        coalesce(i.n_products, 0) as n_products,
        coalesce(i.n_sellers, 0) as n_sellers,
        coalesce(i.items_value, 0) as items_value,
        coalesce(i.freight_value, 0) as freight_value,

        coalesce(p.n_payments, 0) as n_payments,
        coalesce(p.payment_value, 0) as payment_value,
        p.max_installments,
        p.main_payment_type,
        coalesce(p.used_voucher, false) as used_voucher,

        r.review_id,
        r.review_score,
        r.has_comment as has_review_comment,
        r.answered_at as review_answered_at,

        (o.is_delivered and not o.has_date_issue) as has_delivery_metrics
    from {{ ref('stg_orders') }} as o
    left join {{ ref('stg_customers') }} as c using (customer_id)
    left join {{ ref('int_order_items_agg') }} as i using (order_id)
    left join {{ ref('int_order_payments_agg') }} as p using (order_id)
    left join {{ ref('int_order_reviews') }} as r using (order_id)
),

measured as (
    select
        * exclude (has_delivery_metrics),
        items_value + freight_value as order_value,
        (
            coalesce(order_status not in {{ non_revenue_statuses() }}, false)
            and n_items > 0
        ) as is_revenue_order,
        case
            when has_delivery_metrics
                then {{ days_between('purchased_at', 'delivered_at') }}
        end as days_to_deliver,
        -- Calendar days, not timestamps: the promise is a date stored as midnight, so a
        -- parcel arriving at 15:00 on the promised day is on time. Negative = early.
        case
            when has_delivery_metrics
                then {{ days_between('estimated_delivery_at::date', 'delivered_at::date') }}
        end as days_late
    from joined
)

select
    *,
    days_late > 0 as is_late
from measured
