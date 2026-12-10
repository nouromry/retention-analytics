"""Every dbt model as an asset, every dbt test as an asset check."""
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import dagster as dg
from dagster_dbt import DagsterDbtTranslator, DbtCliResource, dbt_assets

from orchestration.resources import WAREHOUSE_POOL, PipelinePaths, dbt_project, dbt_warehouse
from pipelines.dq_report import describe


class Translator(DagsterDbtTranslator):
    """How dbt nodes look in Dagster.

    The default asset keys already fit: a model is schema/name (marts/fct_orders), and the source
    raw.orders is raw/orders, the key of the raw table asset. That is what connects the graph.
    """

    def get_group_name(self, dbt_resource_props: Mapping[str, Any]) -> str | None:
        if dbt_resource_props["resource_type"] == "seed":
            return "seeds"
        folder = dbt_resource_props["fqn"][1]  # staging, intermediate, marts or ml
        return "models" if folder == "ml" else folder

    def get_owners(self, dbt_resource_props: Mapping[str, Any]) -> list[str]:
        return ["team:data"]

    def get_asset_check_spec(self, asset_spec, manifest, unique_id, project):
        spec = super().get_asset_check_spec(asset_spec, manifest, unique_id, project)
        # the same words as in docs/data_quality.md
        return spec and spec._replace(description=describe(manifest["nodes"][unique_id]))


class DbtBuildConfig(dg.Config):
    """Run config, for example to leave out the tests that only fit the full data."""

    exclude: str | None = None


@dbt_assets(
    manifest=dbt_project.manifest_path,
    project=dbt_project,
    dagster_dbt_translator=Translator(),
    pool=WAREHOUSE_POOL,
)
def dbt_models(
    context: dg.AssetExecutionContext,
    dbt: DbtCliResource,
    paths: PipelinePaths,
    config: DbtBuildConfig,
) -> Iterator[Any]:
    target = Path(paths.dbt_target_dir)
    # If dbt can't even start, data_quality_report must not find the results of an older run.
    (target / "run_results.json").unlink(missing_ok=True)

    args = ["build", *(["--exclude", config.exclude] if config.exclude else [])]
    with dbt_warehouse(paths.warehouse):
        build = dbt.cli(args, context=context, target_path=target)
    yield from build.stream()
