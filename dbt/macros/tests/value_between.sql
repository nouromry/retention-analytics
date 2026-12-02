{# Fails for every value outside min and max (both allowed). NULL passes. #}
{% test value_between(model, column_name, min, max) %}
select *
from {{ model }}
where {{ column_name }} not between {{ min }} and {{ max }}
{% endtest %}
