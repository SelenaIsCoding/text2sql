"""Tests for core functionality (no LLM required)."""

import os
import tempfile

import pytest
from sqlalchemy import create_engine, text

from text2sql.database.connection import Database
from text2sql.agent.tools import make_tools, _is_read_only
from text2sql.database.dialects import get_dialect_guide


def _run_tool(name, arguments, db=None):
    """Invoke the same bound tools used by the production agent."""
    tools = make_tools(db)
    selected = next((tool for tool in tools if tool.__name__ == name), None)
    return selected(**arguments)


@pytest.fixture
def sample_db():
    """Create a temporary SQLite database with sample data."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    engine = create_engine("sqlite:///{}".format(path))

    with engine.connect() as conn:
        conn.execute(text("""
            CREATE TABLE customers (
                customer_id INTEGER PRIMARY KEY,
                first_name TEXT NOT NULL,
                last_name TEXT NOT NULL,
                email TEXT,
                country TEXT
            )
        """))
        conn.execute(text("""
            CREATE TABLE orders (
                order_id INTEGER PRIMARY KEY,
                customer_id INTEGER NOT NULL,
                order_date TEXT NOT NULL,
                total REAL NOT NULL,
                FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
            )
        """))
        conn.execute(text("""
            INSERT INTO customers VALUES
            (1, 'Alice', 'Smith', 'alice@example.com', 'USA'),
            (2, 'Bob', 'Jones', 'bob@example.com', 'Canada'),
            (3, 'Charlie', 'Brown', 'charlie@example.com', 'UK')
        """))
        conn.execute(text("""
            INSERT INTO orders VALUES
            (1, 1, '2024-01-15', 100.00),
            (2, 1, '2024-02-20', 250.00),
            (3, 2, '2024-01-10', 75.00)
        """))
        conn.commit()

    db = Database("sqlite:///{}".format(path))
    yield db
    db.engine.dispose()
    try:
        os.unlink(path)
    except PermissionError:
        pass  # Windows holds SQLite files briefly after dispose; OS cleans up on exit


class TestDatabase:
    def test_connection(self, sample_db):
        assert sample_db.test_connection()

    def test_execute(self, sample_db):
        rows = sample_db.execute("SELECT * FROM customers ORDER BY customer_id")
        assert len(rows) == 3
        assert rows[0]["first_name"] == "Alice"

    def test_dialect(self, sample_db):
        assert sample_db.dialect == "sqlite"


class TestExecuteSql:
    def test_select(self, sample_db):
        result = _run_tool(
            "execute_sql",
            {"sql": "SELECT first_name FROM customers ORDER BY customer_id LIMIT 1"},
            db=sample_db,
        )
        assert "Alice" in result

    def test_pragma(self, sample_db):
        result = _run_tool(
            "execute_sql",
            {"sql": "PRAGMA table_info('customers')"},
            db=sample_db,
        )
        assert "first_name" in result

    def test_error_returns_message(self, sample_db):
        result = _run_tool(
            "execute_sql",
            {"sql": "SELECT * FROM nonexistent_table"},
            db=sample_db,
        )
        assert "SQL Error" in result

    def test_blocks_drop(self, sample_db):
        result = _run_tool("execute_sql", {"sql": "DROP TABLE customers"}, db=sample_db)
        assert "Blocked" in result

    def test_blocks_delete(self, sample_db):
        result = _run_tool("execute_sql", {"sql": "DELETE FROM customers"}, db=sample_db)
        assert "Blocked" in result

    def test_blocks_update(self, sample_db):
        result = _run_tool("execute_sql", {"sql": "UPDATE customers SET first_name='x'"}, db=sample_db)
        assert "Blocked" in result

    def test_blocks_insert(self, sample_db):
        result = _run_tool("execute_sql", {"sql": "INSERT INTO customers VALUES (99,'X','Y','z','US')"}, db=sample_db)
        assert "Blocked" in result

    def test_blocks_truncate(self, sample_db):
        result = _run_tool("execute_sql", {"sql": "TRUNCATE TABLE customers"}, db=sample_db)
        assert "Blocked" in result

    def test_allows_with_cte(self, sample_db):
        result = _run_tool(
            "execute_sql",
            {"sql": "WITH cte AS (SELECT 1 as n) SELECT * FROM cte"},
            db=sample_db,
        )
        assert "Blocked" not in result

    def test_allows_replace_scalar_function(self, sample_db):
        result = _run_tool(
            "execute_sql",
            {"sql": "SELECT replace('a###b', '###', ',') AS value"},
            db=sample_db,
        )
        assert "Blocked" not in result

    def test_empty_sql(self, sample_db):
        result = _run_tool("execute_sql", {"sql": ""}, db=sample_db)
        assert "Empty" in result

class TestReadOnly:
    def test_select_allowed(self):
        assert _is_read_only("SELECT * FROM foo")

    def test_with_allowed(self):
        assert _is_read_only("WITH cte AS (SELECT 1) SELECT * FROM cte")

    def test_explain_allowed(self):
        assert _is_read_only("EXPLAIN SELECT * FROM foo")

    def test_show_allowed(self):
        assert _is_read_only("SHOW TABLES")

    def test_pragma_allowed(self):
        assert _is_read_only("PRAGMA table_info('foo')")

    def test_drop_blocked(self):
        assert not _is_read_only("DROP TABLE foo")

    def test_insert_blocked(self):
        assert not _is_read_only("INSERT INTO foo VALUES (1)")

    def test_delete_blocked(self):
        assert not _is_read_only("DELETE FROM foo")

    def test_update_blocked(self):
        assert not _is_read_only("UPDATE foo SET x=1")


class TestReadOnlyBypassPrevention:
    """Regression tests for security bypasses identified in the attack-surface analysis."""

    def test_blocks_writable_cte(self, sample_db):
        # PostgreSQL writable CTE: WITH d AS (DELETE ...) SELECT *
        result = _run_tool(
            "execute_sql",
            {"sql": "WITH d AS (DELETE FROM customers RETURNING *) SELECT * FROM d"},
            db=sample_db,
        )
        assert "Blocked" in result

    def test_blocks_subquery_dml(self, sample_db):
        # DML inside a subquery — DELETE not at line start
        result = _run_tool(
            "execute_sql",
            {"sql": "SELECT * FROM (DELETE FROM customers RETURNING customer_id) AS d"},
            db=sample_db,
        )
        assert "Blocked" in result

    def test_blocks_multistatement(self, sample_db):
        # Two statements on one line — SELECT first, then DELETE
        result = _run_tool(
            "execute_sql",
            {"sql": "SELECT 1; DELETE FROM customers"},
            db=sample_db,
        )
        assert "Blocked" in result

    def test_final_sql_guard_blocks_destructive(self, sample_db):
        # Critical fix: _parse_result must apply _is_read_only to the final SQL
        # even if an invalid statement somehow reaches the runtime.
        from unittest.mock import MagicMock
        from text2sql.pipeline.generate import SQLGenerator

        gen = SQLGenerator.__new__(SQLGenerator)
        gen.db = sample_db
        gen.tracer = None
        from text2sql.agent.runtime import ToolRuntime
        gen.runtime = ToolRuntime(final_sql="DELETE FROM customers")

        mock_msg = MagicMock()
        mock_msg.content = "```sql\nDELETE FROM customers\n```"
        mock_msg.tool_calls = []
        mock_msg.type = "ai"

        result = gen._parse_result("delete all customers", [mock_msg])
        assert result.error is not None
        assert "Blocked" in result.error
        # Confirm no rows were actually deleted
        rows = sample_db.execute("SELECT COUNT(*) AS n FROM customers")
        assert rows[0]["n"] == 3

    def test_accepted_final_sql_is_returned_when_transcript_ends_on_tool(self, sample_db):
        from types import SimpleNamespace
        from text2sql.pipeline.generate import SQLGenerator

        gen = SQLGenerator.__new__(SQLGenerator)
        gen.db = sample_db
        gen.tracer = None
        sql = "SELECT first_name FROM customers ORDER BY customer_id LIMIT 1"
        from text2sql.agent.runtime import ToolRuntime
        gen.runtime = ToolRuntime(final_sql=sql)
        ai_msg = SimpleNamespace(
            content="",
            tool_calls=[{"id": "call_1", "name": "execute_sql", "args": {"sql": sql}}],
            type="ai",
            response_metadata={},
        )
        tool_msg = SimpleNamespace(
            content="first_name\n----------\nAlice\n(1 rows)",
            name="execute_sql",
            tool_call_id="call_1",
            type="tool",
            response_metadata={},
        )

        result = gen._parse_result("first customer", [ai_msg, tool_msg])

        assert result.success
        assert result.sql == sql
        assert result.data == [{"first_name": "Alice"}]


class TestDialects:
    def test_known_dialects(self):
        for d in ["postgresql", "mysql", "sqlite", "mssql", "snowflake", "bigquery"]:
            guide = get_dialect_guide(d)
            assert len(guide) > 50
            assert "table" in guide.lower()

    def test_aliases(self):
        assert "PostgreSQL" in get_dialect_guide("postgres")
        assert "MySQL" in get_dialect_guide("mariadb")

    def test_unknown_fallback(self):
        guide = get_dialect_guide("some_exotic_db")
        assert "information_schema" in guide
