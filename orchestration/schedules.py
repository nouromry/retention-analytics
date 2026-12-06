import dagster as dg

from orchestration.jobs import full_pipeline_job

daily_full_pipeline = dg.ScheduleDefinition(
    name="daily_full_pipeline",
    job=full_pipeline_job,
    cron_schedule="0 6 * * *",
    execution_timezone="Africa/Tunis",
    default_status=dg.DefaultScheduleStatus.STOPPED,
    description="Every day at 06:00. Off by default: the Olist files don't change, so this only "
                "shows how it would run in production.",
)
