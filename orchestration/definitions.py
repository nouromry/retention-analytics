"""The entry point: `dagster dev` in the project root loads `defs` from here."""
import dagster as dg

from orchestration.assets import ALL_ASSETS
from orchestration.jobs import full_pipeline_job, transform_job
from orchestration.resources import PipelinePaths, dbt_resource
from orchestration.schedules import daily_full_pipeline
from orchestration.sensors import csv_change_sensor, log_run_failure

defs = dg.Definitions(
    assets=ALL_ASSETS,
    jobs=[full_pipeline_job, transform_job],
    schedules=[daily_full_pipeline],
    sensors=[csv_change_sensor, log_run_failure],
    resources={"paths": PipelinePaths(), "dbt": dbt_resource},
    # Almost every step needs the warehouse, which takes one process at a time, so parallel step
    # processes would only wait for each other. See WAREHOUSE_POOL in resources.py.
    executor=dg.in_process_executor,
)
