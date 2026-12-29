"""Tests for CLI provider configuration and final-result output."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

from click.testing import CliRunner
from rich.console import Console

from text2sql.cli import main

from text2sql.cli import _configure_openai_compatible_provider


def test_query_outputs_only_final_result(monkeypatch):
    engine = Mock()
    engine.ask.return_value = SimpleNamespace(
        sql="SELECT 1 AS value", data=[{"value": 1}], error=None,
    )
    factory = Mock(return_value=engine)
    monkeypatch.setattr("text2sql.cli.TextSQL", factory)

    result = CliRunner().invoke(main, ["query", "sqlite://", "Get a value"])

    assert result.exit_code == 0
    assert "SELECT 1 AS value" in result.output
    assert "value" in result.output
    assert factory.call_args.kwargs["print_steps"] is False
    assert "Thinking" not in result.output
    assert "tool calls" not in result.output


def test_json_output_is_parseable_and_preserves_file_logging(monkeypatch):
    engine = Mock()
    engine.ask.return_value = SimpleNamespace(
        question="Get a value", sql="SELECT 1 AS value",
        data=[{"value": 1}], error=None, tool_calls_made=2,
    )
    factory = Mock(return_value=engine)
    monkeypatch.setattr("text2sql.cli.TextSQL", factory)

    result = CliRunner().invoke(main, [
        "query", "sqlite://", "Get a value", "--json-output",
        "--step-log-file", "steps.jsonl",
    ])

    assert result.exit_code == 0
    assert json.loads(result.output)["data"] == [{"value": 1}]
    assert factory.call_args.kwargs["print_steps"] is False
    assert factory.call_args.kwargs["step_log_file"] == "steps.jsonl"


def test_ask_outputs_results_without_progress_messages(monkeypatch):
    engine = Mock()
    engine.db.dialect = "sqlite"
    engine.chat.return_value = SimpleNamespace(
        sql="SELECT 1 AS value", data=[{"value": 1}], error=None,
        session_id="session-1", tool_calls_made=2,
    )
    factory = Mock(return_value=engine)
    monkeypatch.setattr("text2sql.cli.TextSQL", factory)

    result = CliRunner().invoke(
        main, ["ask", "sqlite://"], input="Get a value\nGet another value\nquit\n",
    )

    assert result.exit_code == 0
    assert "Connected to sqlite database" in result.output
    assert "SELECT 1 AS value" in result.output
    assert factory.call_args.kwargs["print_steps"] is False
    assert engine.chat.call_args.kwargs["session_id"] == "session-1"
    for message in ("Type questions", "Thinking", "tool calls", "Bye"):
        assert message not in result.output


def test_ask_wraps_long_sql_without_clipping(monkeypatch):
    sql = (
        "SELECT book_title, book_code, book_alias, list_price, "
        "currency, page_count, binding FROM books "
        "WHERE book_code = '123456';"
    )
    engine = Mock()
    engine.db.dialect = "sqlite"
    engine.chat.return_value = SimpleNamespace(
        sql=sql, data=[], error=None, session_id="session-1",
    )
    monkeypatch.setattr("text2sql.cli.TextSQL", Mock(return_value=engine))
    monkeypatch.setattr("text2sql.cli.console", Console(width=40, color_system=None))

    result = CliRunner().invoke(main, ["ask", "sqlite://"], input="Get books\nquit\n")

    assert result.exit_code == 0
    assert "".join(sql.split()) in "".join(result.output.split())


def test_query_reports_empty_results(monkeypatch):
    engine = Mock()
    engine.ask.return_value = SimpleNamespace(sql="SELECT 1 WHERE 0", data=[], error=None)
    monkeypatch.setattr("text2sql.cli.TextSQL", Mock(return_value=engine))

    result = CliRunner().invoke(main, ["query", "sqlite://", "No matches"])

    assert result.exit_code == 0
    assert "未找到匹配结果（0 行）" in result.output


def test_query_shows_fallback_candidate_notice_with_sql(monkeypatch):
    engine = Mock()
    engine.ask.return_value = SimpleNamespace(
        sql="SELECT book_title FROM books", data=[{"book_title": "植物手册"}],
        error=None, commentary="已使用兜底 SQL，结果为候选，可能含不相关记录。",
    )
    monkeypatch.setattr("text2sql.cli.TextSQL", Mock(return_value=engine))

    result = CliRunner().invoke(main, ["query", "sqlite://", "有植物图解图书吗"])

    assert result.exit_code == 0
    assert "SELECT book_title FROM books" in result.output
    assert "结果为候选" in result.output
    assert "植物手册" in result.output


def test_wide_results_display_every_field_in_record_layout(monkeypatch):
    from text2sql.cli import _print_table

    output = __import__("io").StringIO()
    monkeypatch.setattr("text2sql.cli.console", Console(
        file=output, width=60, color_system=None,
    ))
    row = {f"column_{index}": f"value_{index}" for index in range(56)}

    _print_table([row])

    rendered = output.getvalue()
    assert "第 1 条" in rendered
    for column, value in row.items():
        assert column in rendered
        assert value in rendered


def test_regular_results_keep_table_and_literal_values(monkeypatch):
    from text2sql.cli import _print_table

    output = __import__("io").StringIO()
    monkeypatch.setattr("text2sql.cli.console", Console(
        file=output, width=80, color_system=None,
    ))

    _print_table([{"name": "[red]历史选集[/red]", "price": None}])

    rendered = output.getvalue()
    assert "第 1 条" not in rendered
    assert "[red]历史选集[/red]" in rendered
    assert "—" in rendered


def test_interactive_request_error_allows_the_next_question(monkeypatch):
    engine = Mock()
    engine.db.dialect = "sqlite"
    engine.chat.side_effect = [
        TimeoutError("Model request timed out"),
        SimpleNamespace(sql="SELECT 1", data=[{"value": 1}], error=None, session_id="s"),
    ]
    monkeypatch.setattr("text2sql.cli.TextSQL", Mock(return_value=engine))

    result = CliRunner().invoke(main, ["ask", "sqlite://"], input="first\nsecond\nquit\n")

    assert result.exit_code == 0
    assert "Model request timed out" in result.output
    assert "SELECT 1" in result.output
    assert "Traceback" not in result.output
    assert engine.chat.call_count == 2


def test_qwen_uses_siliconflow_environment(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setenv("SILICONFLOW_API_KEY", "test-key")
    monkeypatch.setenv("SILICONFLOW_BASE_URL", "https://example.test/v1")

    _configure_openai_compatible_provider("openai:Qwen/Qwen3-8B")

    assert __import__("os").environ["OPENAI_API_KEY"] == "test-key"
    assert __import__("os").environ["OPENAI_BASE_URL"] == "https://example.test/v1"


def test_provider_configuration_preserves_explicit_openai_settings(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "explicit-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://explicit.test/v1")
    monkeypatch.setenv("SILICONFLOW_API_KEY", "fallback-key")

    _configure_openai_compatible_provider("openai:Qwen/Qwen3-8B")

    assert __import__("os").environ["OPENAI_API_KEY"] == "explicit-key"
    assert __import__("os").environ["OPENAI_BASE_URL"] == "https://explicit.test/v1"
