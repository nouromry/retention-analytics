{# Days from start to end, rounded to 2 decimals. Negative when end is before start. #}
{% macro days_between(start_ts, end_ts) -%}
    round(date_diff('second', {{ start_ts }}, {{ end_ts }}) / 86400.0, 2)
{%- endmacro %}

{# The non_revenue_statuses var as a SQL list: ('canceled', 'unavailable') #}
{% macro non_revenue_statuses() -%}
    ('{{ var("non_revenue_statuses") | join("', '") }}')
{%- endmacro %}

{# True when a date falls in the analysis window (both ends included). #}
{% macro in_analysis_window(date_column) -%}
    ({{ date_column }} between date '{{ var("analysis_start") }}' and date '{{ var("analysis_end") }}')
{%- endmacro %}
