-- One row per order, every status. Filter on is_revenue_order for revenue questions.
select
    -- keys
    o.order_id,
    o.customer_id,
    o.customer_unique_id,
    o.customer_state,

    -- status and time
    o.order_status,
    o.is_revenue_order,
    o.purchased_at,
    o.purchased_at::date as purchase_date,
    date_trunc('month', o.purchased_at)::date as purchase_month,
    {{ in_analysis_window('o.purchased_at::date') }} as is_in_analysis_window,

    -- place in the customer's history (NULL when not a revenue order)
    co.order_number,
    co.order_number = 1 as is_first_order,
    {{ days_between('co.previous_purchased_at', 'co.purchased_at') }} as days_since_previous_order,

    -- the same by purchase day: one person on one day is one purchase
    co.purchase_number,
    co.purchase_number = 1 as is_first_purchase,
    co.purchase_date - co.previous_purchase_date as days_since_previous_purchase,

    -- basket
    o.n_items,
    o.n_products,
    o.n_sellers,

    -- money
    o.items_value,
    o.freight_value,
    o.order_value,

    -- payment
    o.payment_value,
    o.n_payments,
    o.main_payment_type,
    o.max_installments,
    o.used_voucher,

    -- delivery
    o.approved_at,
    o.shipped_at,
    o.delivered_at,
    o.estimated_delivery_at,
    o.is_delivered,
    o.has_date_issue,
    o.days_to_deliver,
    o.days_late,
    o.is_late,

    -- review
    o.review_score,
    o.has_review_comment,
    o.review_answered_at
from {{ ref('int_orders_enriched') }} as o
left join {{ ref('int_customer_orders') }} as co using (order_id)
