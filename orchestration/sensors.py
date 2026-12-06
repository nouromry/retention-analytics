"""Start a run when the source files change, and keep a log of the runs that fail."""
import json
from datetime import UTC, datetime
from pathlib import Path

import dagster as dg
import duckdb

from orchestration.jobs import full_pipeline_job
from orchestration.resources import PipelinePaths
from pipelines.config import RAW_TABLES
from pipelines.load_raw import changed_files

FAILURE_LOG = "pipeline_failures.log"


@dg.sensor(
    job=full_pipeline_job,
    minimum_interval_seconds=60,
    description="Starts full_pipeline_job when a CSV in data/raw_csv is not the one the warehouse "
                "was loaded from (its hash differs from raw._load_log).",
)
def csv_change_sensor(context: dg.SensorEvaluationContext, paths: PipelinePaths):
    csv_dir = Path(paths.csv_dir)
    missing = [t.file for t in RAW_TABLES if not (csv_dir / t.file).exists()]
    if missing:
        return dg.SkipReason(f"Waiting for files: {', '.join(missing)}")

    # Hashing 120 MB and opening the warehouse every minute would be a waste. Sizes and times are
    # enough to see that nothing was touched since the last check.
    stats = {t.file: (csv_dir / t.file).stat() for t in RAW_TABLES}
    seen = json.dumps({name: [s.st_size, s.st_mtime_ns] for name, s in stats.items()})
    if seen == context.cursor:
        return dg.SkipReason("No file was touched since the last check")

    try:
        changed = changed_files(csv_dir, Path(paths.warehouse))
    except (duckdb.IOException, OSError) as e:
        # A run is writing to the warehouse, or a file is still being copied. The cursor stays as
        # it is, so the next check looks again.
        return dg.SkipReason(f"Busy, will check again: {e}")

    # From here on this state of the files is handled: a run that fails is not started again
    # every minute, only when a file changes again.
    context.update_cursor(seen)
    if not changed:
        return dg.SkipReason("The files are the ones already in the warehouse")
    return dg.RunRequest(tags={"changed_files": ", ".join(changed)})


def _root_cause(error, fallback: str) -> str:
    """The innermost error, on one line: the outer ones only say that a step failed."""
    while error and error.cause:
        error = error.cause
    return " ".join((error.message if error else fallback).split())[:500]


@dg.run_failure_sensor(
    default_status=dg.DefaultSensorStatus.RUNNING,
    # Without this, runs started with `dagster job execute` are ignored: they don't record which
    # code location they belong to. This instance only has this project, so "all" is right.
    monitor_all_code_locations=True,
    description="Writes one line per failed step to logs/pipeline_failures.log.",
)
def log_run_failure(context: dg.RunFailureSensorContext, paths: PipelinePaths) -> None:
    run, when = context.dagster_run, datetime.now(UTC).isoformat(timespec="seconds")
    failures = [
        (e.step_key, _root_cause(e.step_failure_data.error, e.message or "unknown error"))
        for e in context.get_step_failure_events()
    ]
    # a run can also fail outside a step, for example when its process is killed
    failures = failures or [("-", _root_cause(None, context.failure_event.message or "unknown"))]

    log = Path(paths.log_dir) / FAILURE_LOG
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as f:
        for step, error in failures:
            f.write(f"{when} | run={run.run_id} | job={run.job_name} | step={step} | {error}\n")
