{#
  Model level. For data we know is imperfect: every row that matches `condition` is a warning,
  and the test fails once they are more than `error_above_pct` percent of the table.

  The severity has to be 'error': with severity 'warn' dbt never looks at error_if, so the data
  could get as bad as it likes. warn_if is what keeps the expected cases a warning.
#}
{% test known_issue(model, condition, error_above_pct) %}
{{ config(
    severity='error',
    warn_if='> 0',
    error_if='> coalesce(max(total_rows) * ' ~ error_above_pct ~ ' / 100.0, 0)'
) }}
select *
from (select *, count(*) over () as total_rows from {{ model }}) as counted
where {{ condition }}
{% endtest %}
