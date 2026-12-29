"""Tests for deterministic schema selection and framework tool integration."""

from datetime import date
from decimal import Decimal
import os
import tempfile
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, text

from text2sql.database.connection import Database
from text2sql.core import TextSQL
from text2sql.pipeline.generate import SQLGenerator
from text2sql.pipeline.result import (
    SQLResult,
)
from text2sql.database.schema import SchemaSelector
from text2sql.agent.runtime import ToolRuntime
from text2sql.observability.step_logging import StepLogger, TerminalStepPrinter
from text2sql.agent.tools import _is_read_only, make_tools


@pytest.fixture
def sample_db():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    engine = create_engine(f"sqlite:///{path}")
    with engine.begin() as conn:
        conn.execute(text("""
            CREATE TABLE customers (
                customer_id INTEGER PRIMARY KEY,
                first_name TEXT NOT NULL
            )
        """))
        conn.execute(text("""
            CREATE TABLE orders (
                order_id INTEGER PRIMARY KEY,
                customer_id INTEGER NOT NULL,
                total REAL NOT NULL,
                FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
            )
        """))
        conn.execute(text(
            "INSERT INTO customers VALUES (1, 'Alice'), (2, 'Bob'), (3, 'Charlie')"
        ))
    db = Database(f"sqlite:///{path}")
    yield db
    db.engine.dispose()
    engine.dispose()
    os.unlink(path)


def test_schema_selector_prefers_relevant_tables_and_keeps_fk_neighbor(sample_db):
    selector = SchemaSelector(sample_db, max_tables=2)

    selected = selector.select("customer order totals")

    assert set(selected) == {"customers", "orders"}
    prompt = selector.format_for_prompt("customer order totals")
    assert "`customer_id`" in prompt
    assert "FK" in prompt


def test_schema_prompt_includes_low_cardinality_values(sample_db):
    prompt = SchemaSelector(sample_db).format_for_prompt("customers")
    assert "Allowed/sample values" in prompt
    assert "'Alice'" in prompt


def test_schema_prompt_merges_maintained_descriptions_and_values(sample_db):
    selector = SchemaSelector(
        sample_db,
        metadata={
            "tables": {
                "customers": {
                    "description": "Customer master data.",
                    "columns": {
                        "first_name": {
                            "description": "Customer given name.",
                            "values": ["maintained-value"],
                        }
                    },
                }
            }
        },
    )

    prompt = selector.format_for_prompt("customers")
    assert "Customer master data." in prompt
    assert "Customer given name." in prompt
    assert "'maintained-value'" in prompt


def test_schema_selector_fuzzy_matches_unsegmented_multilingual_descriptions():
    class StubDatabase:
        def get_schema_summary(self):
            return {
                "audit_log": {
                    "columns": [{"name": "event_id", "type": "INTEGER"}],
                    "foreign_keys": [],
                },
                "books": {
                    "comment": "图书目录",
                    "columns": [
                        {
                            "name": "subject",
                            "type": "TEXT",
                            "comment": "图书主题和所属学科",
                        }
                    ],
                    "foreign_keys": [],
                },
                "users": {
                    "columns": [{"name": "user_id", "type": "INTEGER"}],
                    "foreign_keys": [],
                },
            }

        def get_value_profiles(self, schema):
            return {}

    selected = SchemaSelector(StubDatabase(), max_tables=1).select(
        "查一下主题为数学的图书"
    )

    assert list(selected) == ["books"]


def test_execute_tool_caps_preview_and_records_truncation(sample_db):
    runtime = ToolRuntime()
    execute_sql = make_tools(sample_db, preview_rows=2, runtime=runtime)[0]

    output = execute_sql("SELECT * FROM customers ORDER BY customer_id")

    assert "Alice" in output and "Bob" in output
    assert "Charlie" not in output
    assert "truncated to 2 rows" in output
    record = runtime.executions["SELECT * FROM customers ORDER BY customer_id"]
    assert record.truncated is True


def test_execute_tool_caps_wide_output_by_characters(sample_db):
    execute_sql = make_tools(sample_db, preview_rows=100, preview_chars=55)[0]

    output = execute_sql("SELECT * FROM customers ORDER BY customer_id")

    assert "Output truncated by character limit" in output
    assert len(output) < 200


def test_database_execute_applies_fetch_bound(sample_db):
    rows = sample_db.execute(
        "SELECT * FROM customers ORDER BY customer_id", max_rows=1
    )
    assert len(rows) == 1
    assert rows[0]["first_name"] == "Alice"


def test_final_result_reexecutes_when_requested_rows_exceed_preview(sample_db):
    generator = SQLGenerator.__new__(SQLGenerator)
    generator.db = sample_db
    generator.tracer = None
    generator.runtime = ToolRuntime()
    generator.tools = make_tools(
        sample_db, preview_rows=1, runtime=generator.runtime
    )
    sql = "SELECT * FROM customers ORDER BY customer_id"
    generator.tools[0](sql)
    generator.runtime.final_sql = sql
    message = SimpleNamespace(
        content=f'{{"sql": {sql!r}, "commentary": ""}}'.replace("'", '"'),
        tool_calls=[],
        type="ai",
        response_metadata={},
    )

    result = generator._parse_result("all customers", [message], max_rows=2)

    assert result.success
    assert len(result.data) == 2


def test_result_assembler_preserves_model_limit(sample_db):
    generator = SQLGenerator.__new__(SQLGenerator)
    generator.db = sample_db
    generator.tracer = None
    generator.runtime = ToolRuntime()
    sql = "SELECT first_name FROM customers LIMIT 1"
    generator.runtime.final_sql = sql
    message = SimpleNamespace(content=sql, tool_calls=[], type="ai")
    result = generator._parse_result("列出所有客户", [message])
    assert result.success and result.sql == sql
    assert len(result.data) == 1


def test_empty_final_result_is_valid(sample_db):
    generator = SQLGenerator.__new__(SQLGenerator)
    generator.db = sample_db
    generator.tracer = None
    generator.runtime = ToolRuntime()
    generator.tools = []
    message = SimpleNamespace(
        content='{"sql":"SELECT * FROM customers WHERE first_name = \'Nobody\'",'
        '"commentary":""}',
        tool_calls=[],
        type="ai",
        response_metadata={},
    )

    generator.runtime.final_sql = "SELECT * FROM customers WHERE first_name = 'Nobody'"
    result = generator._parse_result("find Nobody", [message])

    assert result.success
    assert result.data == []
    assert result.error is None


def test_repeated_empty_exploration_is_not_promoted_to_final(sample_db):
    generator = SQLGenerator.__new__(SQLGenerator)
    generator.db = sample_db
    generator.tracer = None
    generator.runtime = ToolRuntime()
    generator.tools = []
    sql = "SELECT * FROM customers WHERE first_name = 'Nobody'"
    messages = []
    for call_id in ("call_1", "call_2"):
        messages.extend(
            [
                SimpleNamespace(
                    content="",
                    tool_calls=[
                        {"id": call_id, "name": "execute_sql", "args": {"sql": sql}}
                    ],
                    type="ai",
                    response_metadata={},
                ),
                SimpleNamespace(
                    content="Query executed successfully. 0 rows returned.",
                    name="execute_sql",
                    tool_call_id=call_id,
                    type="tool",
                    response_metadata={},
                ),
            ]
        )

    result = generator._parse_result("find Nobody", messages)

    assert not result.success
    assert result.sql == ""
    assert result.data == []
    assert result.error == "No final query accepted."


@pytest.mark.parametrize("content", [
    "SELECT first_name FROM customers",
    '{"sql": "SELECT first_name FROM customers"}',
    "```sql\nDELETE FROM customers\n```",
])
def test_text_sql_without_final_submission_is_not_executed(sample_db, monkeypatch, content):
    generator = SQLGenerator.__new__(SQLGenerator)
    generator.db = sample_db
    generator.tracer = None
    generator.runtime = ToolRuntime()
    monkeypatch.setattr(sample_db, "execute", lambda *args, **kwargs: pytest.fail(
        "Text SQL must not be executed without an accepted final submission"
    ))
    message = SimpleNamespace(content=content, tool_calls=[], type="ai", response_metadata={})

    result = generator._parse_result("customers", [message])

    assert not result.success
    assert result.sql == ""
    assert result.error == "No final query accepted."


def test_tool_error_text_is_not_parsed_as_final_sql(sample_db):
    generator = SQLGenerator.__new__(SQLGenerator)
    generator.db = sample_db
    generator.tracer = None
    generator.runtime = ToolRuntime()
    tool_message = SimpleNamespace(
        content="Blocked: only SELECT/WITH queries are allowed.",
        name="execute_sql",
        tool_call_id="call_1",
        type="tool",
        response_metadata={},
    )
    ai_message = SimpleNamespace(
        content="",
        tool_calls=[{"id": "call_1", "name": "execute_sql", "args": {"sql": "DROP TABLE x"}}],
        type="ai",
        response_metadata={},
    )

    result = generator._parse_result("bad query", [ai_message, tool_message])

    assert not result.success
    assert result.sql == ""


def test_framework_tool_returns_json_safe_result():
    engine = TextSQL.__new__(TextSQL)
    engine.ask = lambda question, max_rows=None: SQLResult(
        question=question,
        sql="SELECT 1",
        data=[{"amount": Decimal("1.20"), "day": date(2026, 9, 17)}],
    )

    tool = engine.as_tool(max_rows=25)
    result = tool("amount by day")

    assert tool.__name__ == "query_database"
    assert result["success"] is True
    assert result["data"] == [{"amount": "1.20", "day": "2026-09-17"}]


def test_mutating_pragma_is_blocked():
    assert not _is_read_only("PRAGMA writable_schema=ON")


def test_step_logger_records_ordered_jsonl_events(tmp_path):
    import json

    path = tmp_path / "steps.jsonl"
    logger = StepLogger(path, max_output_chars=30)
    query_id = logger.start("count customers")
    logger.record(query_id, "schema.selected", {"schema": "x" * 100})
    logger.record(query_id, "query.completed", {"success": True})

    events = [json.loads(line) for line in path.read_text().splitlines()]
    assert [event["step"] for event in events] == [
        "query.received",
        "schema.selected",
        "query.completed",
    ]
    assert all(event["query_id"] == query_id for event in events)
    assert events[1]["output"]["truncated"] is True


def test_terminal_step_printer_prints_step_name_and_output():
    import io

    stream = io.StringIO()
    printer = TerminalStepPrinter(stream=stream)
    printer.record("schema.selected", {"tables": ["customers"]})

    rendered = stream.getvalue()
    assert "[text2sql] schema.selected" in rendered
    assert '"customers"' in rendered
