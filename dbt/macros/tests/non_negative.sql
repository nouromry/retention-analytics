{# Fails for every value below 0. NULL passes: use not_null for that. #}
{% test non_negative(model, column_name) %}
select *
from {{ model }}
where {{ column_name }} < 0
{% endtest %}
