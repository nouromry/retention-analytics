"""Turn the last dbt run into docs/data_quality.md.

    python -m pipelines.dq_report        # after `dbt build`; `make dq` does both

Reads dbt/target/run_results.json (what happened) and manifest.json (what each test means).
Exits with 1 when a test failed or could not run, so it can stop a pipeline.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from pipelines.config import DOCS_DIR, PROJECT_ROOT

TARGET_DIR = PROJECT_ROOT / "dbt" / "target"

# dbt status -> status in the report. "error" means the test itself could not run.
STATUS = {"pass": "pass", "warn": "warn", "fail": "fail", "error": "fail", "skipped": "skipped"}
# problems first
ORDER = {"fail": 0, "skipped": 1, "warn": 2, "pass": 3}
ICON = {"fail": "❌ fail", "skipped": "⏭️ skipped", "warn": "⚠️ warn", "pass": "✅ pass"}


@dataclass(frozen=True)
class TestResult:
    __test__ = False  # the name starts with "Test", but pytest must not collect it

    name: str
    kind: str          # not_null, unique, ..., or "singular" for the files in dbt/tests/
    model: str
    status: str        # pass, warn, fail, skipped
    failures: int | None  # None when the test did not run
    severity: str
    description: str
    failures_table: str


@dataclass(frozen=True)
class Run:
    generated_at: str
    tests: list[TestResult]
    broken_models: list[str]  # models that dbt could not build

    @property
    def ok(self) -> bool:
        return not self.broken_models and all(t.status in ("pass", "warn") for t in self.tests)


def _plain(value: object) -> str:
    """ref('dim_date') -> dim_date, var('x') -> x, anything else as it is."""
    m = re.fullmatch(r"\s*(?:ref|var)\(\s*['\"](.+?)['\"]\s*\)\s*", str(value))
    return m.group(1) if m else str(value)


def describe(node: dict) -> str:
    """The description written in the project, or one built from the test's arguments."""
    if text := " ".join((node.get("description") or "").split()):
        return text
    meta = node.get("test_metadata") or {}
    args = {k: _plain(v) for k, v in (meta.get("kwargs") or {}).items() if k != "values"}
    col = f"`{args.get('column_name')}`"
    match meta.get("name"):
        case "unique":
            return f"{col} has no duplicates"
        case "not_null":
            return f"{col} is never missing"
        case "not_empty_string":
            return f"{col} is never empty text"
        case "non_negative":
            return f"{col} is never below 0"
        case "value_between":
            return f"{col} is between {args['min']} and {args['max']}"
        case "row_count_between":
            return f"The table has {int(args['min']):,} to {int(args['max']):,} rows"
        case "relationships":
            return f"{col} exists in {args['to']}.{args['field']}"
        case "accepted_values":
            return f"{col} is one of: {', '.join(map(str, meta['kwargs']['values']))}"
    return node["name"]


def describe_severity(node: dict) -> str:
    """What happens when rows fail: 'error', 'warn', or 'warn, error above a limit'."""
    config = node["config"]
    if config["severity"].lower() == "warn":
        return "warn"  # dbt ignores error_if in this case
    if config["warn_if"] == config["error_if"]:
        return "error"
    pct = ((node.get("test_metadata") or {}).get("kwargs") or {}).get("error_above_pct")
    limit = f"above {pct}% of rows" if pct is not None else f"if {config['error_if']}"
    return f"warn, error {limit}"


def _model_name(node: dict) -> str:
    """The tested model. Singular tests can read several."""
    ids = [node["attached_node"]] if node.get("attached_node") else node["depends_on"]["nodes"]
    return ", ".join(i.split(".")[-1] for i in ids)


def load_run(target_dir: Path = TARGET_DIR) -> Run:
    files = [target_dir / "run_results.json", target_dir / "manifest.json"]
    for f in files:
        if not f.exists():
            raise FileNotFoundError(f"{f} not found - run `dbt build` first (or `make dq`)")
    run_results, manifest = (json.loads(f.read_text(encoding="utf-8")) for f in files)

    tests, broken = [], []
    for r in run_results["results"]:
        uid = r["unique_id"]
        if not uid.startswith("test."):
            if r["status"] == "error":
                broken.append(uid.split(".")[-1])
            continue
        node = manifest["nodes"][uid]
        status = STATUS[r["status"]]
        ran = r["status"] in ("pass", "warn", "fail")
        tests.append(TestResult(
            name=node["name"],
            kind=(node.get("test_metadata") or {}).get("name", "singular"),
            model=_model_name(node),
            status=status,
            failures=r["failures"] if ran else None,
            severity=describe_severity(node),
            description=describe(node),
            failures_table=(node.get("relation_name") or "").replace('"', ""),
        ))
    if not tests:
        raise ValueError("The last dbt command ran no tests - run `dbt build` first (or `make dq`)")
    tests.sort(key=lambda t: (ORDER[t.status], t.model, t.kind, t.name))
    return Run(run_results["metadata"]["generated_at"], tests, broken)


def summary_line(run: Run) -> str:
    n = Counter(t.status for t in run.tests)
    line = (f"{len(run.tests)} tests: {n['pass']} passed, {n['warn']} warnings, "
            f"{n['fail']} failed, {n['skipped']} skipped")
    if run.broken_models:
        line += f"; {len(run.broken_models)} models could not be built"
    return line


def _table(header: list[str], rows: list[list[str]]) -> str:
    def line(cells: list[str]) -> str:
        # a | inside a cell (SQL's ||) would start a new column
        return "| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |"

    return "\n".join([line(header), "|" + "---|" * len(header), *map(line, rows)])


def _count(t: TestResult) -> str:
    return "-" if t.failures is None else f"{t.failures:,}"


def build_report(run: Run) -> str:
    parts = [
        "# Data quality",
        f"_From the dbt run of {run.generated_at[:16].replace('T', ' ')} UTC. "
        "Generated by `python -m pipelines.dq_report`._",
        f"**{summary_line(run)}**",
    ]
    if run.broken_models:
        parts.append("Models that could not be built: " + ", ".join(run.broken_models))

    attention = [t for t in run.tests if t.status != "pass"]
    if attention:
        parts += [
            "## Needs attention",
            "The failing rows are in the warehouse, in the table named in the last column.",
            _table(["status", "model", "what it checks", "failing rows", "severity",
                    "rows saved in"],
                   [[ICON[t.status], t.model, t.description, _count(t), t.severity,
                     f"`{t.failures_table}`"] for t in attention]),
        ]

    kinds = Counter(t.kind for t in run.tests)
    parts += [
        "## Tests by type",
        _table(["type", "tests"],
               [[k, str(n)] for k, n in sorted(kinds.items(), key=lambda x: (-x[1], x[0]))]),
        "## All tests",
        _table(["model", "type", "what it checks", "status", "failing rows", "severity"],
               [[t.model, t.kind, t.description, ICON[t.status], _count(t), t.severity]
                for t in run.tests]),
    ]
    return "\n\n".join(parts) + "\n"


def write_report(target_dir: Path = TARGET_DIR, out: Path = DOCS_DIR / "data_quality.md") -> Run:
    run = load_run(target_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_report(run), encoding="utf-8")
    return run


def main() -> int:
    try:
        run = write_report()
    except (FileNotFoundError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(f"Wrote {DOCS_DIR / 'data_quality.md'}")
    print(summary_line(run))
    return 0 if run.ok else 1


if __name__ == "__main__":
    sys.exit(main())
