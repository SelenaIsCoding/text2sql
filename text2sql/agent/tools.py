"""Tool definitions for text2sql.

`make_tools()` returns a plain Python function bound to a database instance.
Its type hints and docstring are converted into a JSON tool schema.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from text2sql.database.connection import Database
    from text2sql.agent.runtime import ToolRuntime

_DESTRUCTIVE_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE|MERGE|GRANT|REVOKE|EXEC|EXECUTE|CALL)\b",
    re.IGNORECASE,
)


def _is_read_only(sql: str) -> bool:
    """Check that SQL is read-only (SELECT/WITH/EXPLAIN/SHOW/PRAGMA only)."""
    # Strip comments before checking
    stripped = re.sub(r'--[^\n]*', '', sql)  # single-line comments
    stripped = re.sub(r'/\*.*?\*/', '', stripped, flags=re.DOTALL)  # block comments
    stripped = stripped.strip().rstrip(";").strip()
    if not stripped:
        return False
    first_word = stripped.split()[0].upper()
    if first_word not in ("SELECT", "WITH", "EXPLAIN", "DESCRIBE", "SHOW", "PRAGMA"):
        return False
    # Assignment-style PRAGMAs mutate connection/database state. Metadata
    # inspection forms such as PRAGMA table_info('x') remain allowed.
    if first_word == "PRAGMA" and "=" in stripped:
        return False
    if _DESTRUCTIVE_PATTERN.search(stripped):
        return False
    return True


def _format_results(rows: list[dict], max_chars: int = 12_000) -> str:
    """Format query results as a pipe-delimited table string."""
    if not rows:
        return "Query executed successfully. 0 rows returned."
    cols = list(rows[0].keys())
    lines = [" | ".join(str(c) for c in cols)]
    lines.append("-" * len(lines[0]))
    shown = 0
    for row in rows:
        line = " | ".join(str(row[c]) for c in cols)
        if sum(len(item) + 1 for item in lines) + len(line) > max_chars:
            break
        lines.append(line)
        shown += 1
    if shown < len(rows):
        lines.append(
            f"(Output truncated by character limit: showing {shown} of {len(rows)} preview rows.)"
        )
    else:
        lines.append(f"({len(rows)} rows)")
    return "\n".join(lines)


def make_tools(
    db: Database,
    preview_rows: int = 100,
    preview_chars: int = 12_000,
    runtime: ToolRuntime | None = None,
) -> list:
    """Create the text2sql execution tool bound to a database.

    Returns plain Python functions. Each function has a
    type-hinted signature and a docstring; the native agent loop derives a JSON
    tool schema from them.
    """

    def execute_sql(sql: str) -> str:
        """Execute a read-only SQL query and return results.

        Use this for everything: exploring schema metadata (information_schema,
        PRAGMA, etc.), testing your queries, and running the final answer.
        If the query errors, read the error message, fix, and retry.
        Only SELECT, WITH, EXPLAIN, SHOW, DESCRIBE, and PRAGMA are allowed.
        """
        if not sql.strip():
            return "Empty SQL query."
        if not _is_read_only(sql):
            return "Blocked: only SELECT/WITH/SHOW/DESCRIBE/PRAGMA queries are allowed."
        try:
            fetched = db.execute(sql, max_rows=preview_rows + 1)
            truncated = len(fetched) > preview_rows
            rows = fetched[:preview_rows]
            if runtime is not None:
                runtime.record(sql, rows, truncated)
            output = _format_results(rows, max_chars=preview_chars)
            if truncated:
                output += f"\n(Result preview truncated to {preview_rows} rows.)"
            return output
        except Exception as e:
            return f"SQL Error: {e}"

    return [execute_sql]
