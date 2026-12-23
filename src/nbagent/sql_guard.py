"""Static safety checks for LLM-generated SQL.

Defence in depth: this guard rejects anything that is not a single SELECT over allow-listed
tables, and the database connection itself is opened read-only (see db.py). Neither layer
alone is trusted.
"""

from __future__ import annotations

import sqlglot
from sqlglot import exp

FORBIDDEN = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Create,
    exp.Alter,
    exp.Command,
    exp.Pragma,
    exp.Attach,
    exp.Detach,
    exp.Merge,
    exp.TruncateTable,
)


class UnsafeSQLError(ValueError):
    """Raised when generated SQL fails validation."""


def _cte_names(tree: exp.Expression) -> set[str]:
    return {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}


def validate_sql(sql: str, allowed_tables: set[str], max_rows: int = 500) -> str:
    """Return a safe, LIMITed version of `sql` or raise UnsafeSQLError."""
    cleaned = sql.strip().rstrip(";").strip()
    if not cleaned:
        raise UnsafeSQLError("Empty SQL")
    try:
        statements = sqlglot.parse(cleaned, read="sqlite")
    except sqlglot.errors.ParseError as e:
        raise UnsafeSQLError(f"SQL does not parse: {e}") from e
    statements = [s for s in statements if s is not None]
    if len(statements) != 1:
        raise UnsafeSQLError("Exactly one SQL statement is allowed")
    tree = statements[0]

    if not isinstance(tree, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
        raise UnsafeSQLError(f"Only SELECT queries are allowed, got {type(tree).__name__}")
    for node_type in FORBIDDEN:
        if tree.find(node_type) is not None:
            raise UnsafeSQLError(f"Forbidden operation: {node_type.__name__}")

    ctes = _cte_names(tree)
    allowed = {t.lower() for t in allowed_tables}
    for table in tree.find_all(exp.Table):
        name = table.name.lower()
        if name in ctes:
            continue
        if table.db:  # e.g. other_db.table or sqlite_master via schema prefix
            raise UnsafeSQLError(f"Schema-qualified tables are not allowed: {table.sql()}")
        if name not in allowed:
            raise UnsafeSQLError(f"Table not allowed: {name}")

    if tree.args.get("limit") is None:
        tree = tree.limit(max_rows)
    return tree.sql(dialect="sqlite")
