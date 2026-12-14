"""Phase 8: "Ask the data", an AI analyst that answers questions with SQL on our data.

question -> classify -> generate SQL -> validate (sqlglot) -> execute (DuckDB, locked down) ->
answer. The model only sees ai_analyst/catalog.json; the data stays in DuckDB.
"""
