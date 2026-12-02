{# Model level. Fails with one row when the table has too few or too many rows. #}
{% test row_count_between(model, min, max) %}
select *
from (select count(*) as row_count from {{ model }}) as counted
where row_count not between {{ min }} and {{ max }}
{% endtest %}
