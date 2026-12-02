{# Text -> timestamp. Empty or unreadable values become NULL. #}
{% macro parse_ts(column) -%}
    try_strptime(nullif(trim({{ column }}), ''), '%Y-%m-%d %H:%M:%S')
{%- endmacro %}

{# Zip prefixes are text: "1037" and "01037" are the same place. #}
{% macro clean_zip(column) -%}
    lpad(nullif(trim({{ column }}), ''), 5, '0')
{%- endmacro %}

{# Lower case, no outer spaces, empty becomes NULL. #}
{% macro clean_text(column) -%}
    nullif(lower(trim({{ column }})), '')
{%- endmacro %}
