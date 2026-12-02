{# Fails for text that is empty or only spaces. NULL passes: use not_null for that. #}
{% test not_empty_string(model, column_name) %}
select *
from {{ model }}
where trim({{ column_name }}) = ''
{% endtest %}
