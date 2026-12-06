"""Olist CSVs -> raw tables in DuckDB. pipelines/download.py and load_raw.py do the work."""

from collections.abc import Iterator
from pathlib import Path

import dagster as dg

from orchestration.resources import WAREHOUSE_POOL, PipelinePaths
from pipelines.config import RAW_SCHEMA, RAW_TABLES, RawTable
from pipelines.download import download
from pipelines.load_raw import file_sha256, load_all

OWNERS = ["team:data"]


@dg.asset(
    group_name="raw",
    owners=OWNERS,
    kinds={"csv"},
    description="The 9 Olist CSV files. Downloads them from Kaggle only when one is missing.",
)
def raw_csv_files(paths: PipelinePaths) -> dg.MaterializeResult:
    csv_dir = download(Path(paths.csv_dir))
    files = [csv_dir / t.file for t in RAW_TABLES]
    return dg.MaterializeResult(metadata={
        "folder": dg.MetadataValue.path(str(csv_dir)),
        "total_size_mb": round(sum(f.stat().st_size for f in files) / 1e6, 1),
        "files": dg.MetadataValue.table([
            dg.TableRecord({"file": f.name, "bytes": f.stat().st_size, "sha256": file_sha256(f)})
            for f in files
        ]),
    })


def raw_key(table: RawTable) -> dg.AssetKey:
    """raw/orders: also the key dagster-dbt gives to the dbt source raw.orders."""
    return dg.AssetKey([RAW_SCHEMA, table.name])


@dg.multi_asset(
    specs=[
        dg.AssetSpec(
            raw_key(t),
            deps=[raw_csv_files],
            group_name="raw",
            owners=OWNERS,
            kinds={"duckdb"},
            description=f"`{t.file}` exactly as it arrives: every column is text, plus "
                        "`_source_file` and `_loaded_at`. Only reloaded when the file changes.",
        )
        for t in RAW_TABLES
    ],
    can_subset=True,
    pool=WAREHOUSE_POOL,
)
def raw_tables(
    context: dg.AssetExecutionContext, paths: PipelinePaths
) -> Iterator[dg.MaterializeResult]:
    selected = tuple(t for t in RAW_TABLES if raw_key(t) in context.selected_asset_keys)
    # load_all closes its connection before it returns, so the warehouse is free for dbt
    results = load_all(Path(paths.csv_dir), Path(paths.warehouse), selected, skip_unchanged=True)
    for table, r in zip(selected, results, strict=True):
        if r.skipped:
            context.log.info(f"raw.{r.table}: {table.file} has not changed, reload skipped")
        else:
            context.log.info(f"raw.{r.table}: loaded {r.rows:,} rows from {table.file}")
        yield dg.MaterializeResult(
            asset_key=raw_key(table),
            metadata={
                "dagster/row_count": r.rows,
                "file_sha256": r.sha256,
                "reloaded": not r.skipped,
            },
            data_version=dg.DataVersion(r.sha256),
        )
