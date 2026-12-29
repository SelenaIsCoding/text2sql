"""Native agent loop, SQL exploration, workflow safeguards, and fallback retrieval."""

import os
import tempfile
import types
from unittest.mock import Mock, patch

import pytest
from sqlalchemy import create_engine, text, text as sql_text

from tests.agent_helpers import ScriptedBackend, execute, finish, library_db, plan
from text2sql import TextSQL
from text2sql.agent import loop as agent_mod
from text2sql.agent.fallback import complete_keyword_fallback, literal_terms
from text2sql.agent.loop import (
    AIMessage,
    HumanMessage,
    NativeAgent,
    ToolMessage,
    _function_to_schema,
    create_deep_agent,
)
from text2sql.agent.runtime import ToolRuntime
from text2sql.agent.workflow import (
    _remove_unrequested_name_expansions,
    make_workflow_tools,
)
from text2sql.database.connection import Database


# Agent

def _text_block(text):
    return types.SimpleNamespace(type="text", text=text)


def _tool_use_block(id, name, input):
    return types.SimpleNamespace(type="tool_use", id=id, name=name, input=input)


class _FakeAnthropicResponse:
    def __init__(self, content, input_tokens, output_tokens):
        self.content = content
        self.usage = types.SimpleNamespace(
            input_tokens=input_tokens, output_tokens=output_tokens
        )


class _FakeAnthropicMessages:
    def __init__(self, scripted):
        self._scripted = list(scripted)
        self.calls = []  # captured kwargs per create() call

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self._scripted.pop(0)


class _FakeAnthropicClient:
    def __init__(self, scripted):
        self.messages = _FakeAnthropicMessages(scripted)

    def with_options(self, **kwargs):
        self.request_options = kwargs
        return self


def _patch_anthropic(scripted):
    """Patch anthropic.Anthropic so the backend picks up a scripted fake client."""
    holder = {}

    def factory(*args, **kwargs):
        client = _FakeAnthropicClient(scripted)
        holder["client"] = client
        return client

    return patch("anthropic.Anthropic", factory), holder


class _FakeOAToolCall:
    def __init__(self, id, name, arguments):
        self.id = id
        self.type = "function"
        self.function = types.SimpleNamespace(name=name, arguments=arguments)


class _FakeOAChoice:
    def __init__(self, content, tool_calls):
        self.message = types.SimpleNamespace(content=content, tool_calls=tool_calls)


class _FakeOAResponse:
    def __init__(self, content, tool_calls, prompt_tokens, completion_tokens):
        self.choices = [_FakeOAChoice(content, tool_calls)]
        self.usage = types.SimpleNamespace(
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens
        )


class _FakeOACompletions:
    def __init__(self, scripted):
        self._scripted = list(scripted)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self._scripted.pop(0)


class _FakeOAClient:
    def __init__(self, scripted, **kwargs):
        self.init_kwargs = kwargs
        self.chat = types.SimpleNamespace(completions=_FakeOACompletions(scripted))

    def with_options(self, **kwargs):
        self.request_options = kwargs
        return self


def _make_echo_tools(log):
    def run_query(sql: str) -> str:
        """Run a query and return a result. Only used for tests."""
        log.append(("run_query", sql))
        return "col\n---\nvalue"

    return [run_query]


class TestSchema:
    def test_single_required_string(self):
        def f(sql: str) -> str:
            """Docstring here."""
            return sql

        schema = _function_to_schema(f)
        assert schema["name"] == "f"
        assert schema["description"] == "Docstring here."
        assert schema["parameters"] == {
            "type": "object",
            "properties": {"sql": {"type": "string"}},
            "required": ["sql"],
        }

    def test_types_and_defaults(self):
        def g(a: int, b: bool = False, c: float = 1.0) -> str:
            """G."""
            return ""

        params = _function_to_schema(g)["parameters"]
        assert params["properties"] == {
            "a": {"type": "integer"},
            "b": {"type": "boolean"},
            "c": {"type": "number"},
        }
        assert params["required"] == ["a"]


class TestMessageShapes:
    def test_toolmessage_detected_by_name_and_id_only(self):
        ai = AIMessage(content="hi", tool_calls=[{"id": "1", "name": "x", "args": {}}])
        tool = ToolMessage(content="out", name="x", tool_call_id="1")
        human = HumanMessage(content="q")
        # Only ToolMessage exposes both name and tool_call_id.
        assert hasattr(tool, "name") and hasattr(tool, "tool_call_id")
        assert not hasattr(ai, "name") and not hasattr(ai, "tool_call_id")
        assert not hasattr(human, "name") and not hasattr(human, "tool_call_id")
        # Only AIMessage exposes tool_calls.
        assert hasattr(ai, "tool_calls")
        assert not hasattr(tool, "tool_calls")
        assert not hasattr(human, "tool_calls")
        # response_metadata present on all three.
        assert ai.response_metadata == {} and tool.response_metadata == {}


class TestAnthropicLoop:
    def test_single_call_mode_stops_after_successful_execute_sql(self):
        calls = []

        def execute_sql(sql: str) -> str:
            """Execute final SQL."""
            calls.append(sql)
            return "value\n-----\n1"

        scripted = [
            _FakeAnthropicResponse(
                content=[
                    _text_block("Plan: select the requested constant."),
                    _tool_use_block("toolu_1", "execute_sql", {"sql": "SELECT 1"}),
                ],
                input_tokens=100,
                output_tokens=20,
            )
        ]
        patcher, holder = _patch_anthropic(scripted)
        with patcher:
            agent = create_deep_agent(
                model="anthropic:claude-sonnet-4-6",
                tools=[execute_sql],
                system_prompt="SYS",
                stop_after_successful_execute=True,
            )
            result = agent.invoke({"messages": [{"role": "user", "content": "one"}]})

        assert [message.type for message in result["messages"]] == ["human", "ai", "tool"]
        assert calls == ["SELECT 1"]
        assert len(holder["client"].messages.calls) == 1

    def test_sql_error_retry_message_requires_preserving_original_scope(self):
        calls = []

        def execute_sql(sql: str) -> str:
            """Execute final SQL."""
            calls.append(sql)
            if len(calls) == 1:
                return "SQL Error: invalid syntax"
            return "genre | count\n文学类 | 1\n历史类 | 1"

        scripted = [
            _FakeAnthropicResponse(
                content=[
                    _tool_use_block("toolu_1", "execute_sql", {"sql": "bad sql"}),
                ],
                input_tokens=100,
                output_tokens=20,
            ),
            _FakeAnthropicResponse(
                content=[
                    _tool_use_block("toolu_2", "execute_sql", {"sql": "SELECT 1"}),
                ],
                input_tokens=120,
                output_tokens=20,
            ),
        ]
        patcher, holder = _patch_anthropic(scripted)
        with patcher:
            agent = create_deep_agent(
                model="anthropic:claude-sonnet-4-6",
                tools=[execute_sql],
                system_prompt="SYS",
                stop_after_successful_execute=True,
            )
            result = agent.invoke(
                {"messages": [{"role": "user", "content": "count all genres"}]}
            )

        assert calls == ["bad sql", "SELECT 1"]
        assert "preserving every filter" in result["messages"][2].content
        retry_payload = holder["client"].messages.calls[1]["messages"]
        assert "do not reduce the requested scope" in str(retry_payload)

    def test_tool_round_trip(self):
        log = []
        tools = _make_echo_tools(log)
        scripted = [
            _FakeAnthropicResponse(
                content=[
                    _text_block("Let me run a query."),
                    _tool_use_block("toolu_1", "run_query", {"sql": "SELECT 1"}),
                ],
                input_tokens=100,
                output_tokens=20,
            ),
            _FakeAnthropicResponse(
                content=[_text_block("```sql\nSELECT 1\n```")],
                input_tokens=130,
                output_tokens=10,
            ),
        ]
        patcher, holder = _patch_anthropic(scripted)
        with patcher:
            agent = create_deep_agent(
                model="anthropic:claude-sonnet-4-6",
                tools=tools,
                system_prompt="SYS",
            )
            result = agent.invoke({"messages": [{"role": "user", "content": "count"}]})

        msgs = result["messages"]
        # Human, AI(tool_call), Tool, AI(final)
        assert [m.type for m in msgs] == ["human", "ai", "tool", "ai"]
        # Tool executed once with the given args.
        assert log == [("run_query", "SELECT 1")]
        # Tool message wired correctly.
        tool_msg = msgs[2]
        assert tool_msg.name == "run_query"
        assert tool_msg.tool_call_id == "toolu_1"
        assert "value" in tool_msg.content
        # Final message carries the SQL text.
        assert "SELECT 1" in msgs[-1].content
        # Usage + timestamp metadata on both AI messages.
        for ai in (msgs[1], msgs[3]):
            assert ai.response_metadata["usage"]["input_tokens"] > 0
            assert ai.response_metadata["usage"]["output_tokens"] > 0
            assert ai.response_metadata["timestamp"] > 0

    def test_second_call_includes_tool_result_and_cache_control(self):
        log = []
        tools = _make_echo_tools(log)
        scripted = [
            _FakeAnthropicResponse(
                content=[_tool_use_block("toolu_9", "run_query", {"sql": "SELECT 2"})],
                input_tokens=50,
                output_tokens=5,
            ),
            _FakeAnthropicResponse(
                content=[_text_block("done")],
                input_tokens=60,
                output_tokens=5,
            ),
        ]
        patcher, holder = _patch_anthropic(scripted)
        with patcher:
            agent = create_deep_agent("anthropic:m", tools, "SYS")
            agent.invoke({"messages": [{"role": "user", "content": "go"}]})

        calls = holder["client"].messages.calls
        assert len(calls) == 2
        # System prompt carries prompt-caching cache_control.
        sys_blocks = calls[0]["system"]
        assert sys_blocks[0]["cache_control"] == {"type": "ephemeral"}
        # Tool schema derived and passed.
        assert calls[0]["tools"][0]["name"] == "run_query"
        assert "input_schema" in calls[0]["tools"][0]
        # Second call feeds the tool result back as a user/tool_result turn.
        second_msgs = calls[1]["messages"]
        tool_result_turns = [
            m
            for m in second_msgs
            if m["role"] == "user"
            and isinstance(m["content"], list)
            and any(b.get("type") == "tool_result" for b in m["content"])
        ]
        assert tool_result_turns, "tool_result not fed back to the model"
        block = tool_result_turns[0]["content"][0]
        assert block["tool_use_id"] == "toolu_9"

    def test_final_answer_without_tools(self):
        tools = _make_echo_tools([])
        scripted = [
            _FakeAnthropicResponse(
                content=[_text_block("```sql\nSELECT 42\n```")],
                input_tokens=10,
                output_tokens=3,
            )
        ]
        patcher, _ = _patch_anthropic(scripted)
        with patcher:
            agent = create_deep_agent("anthropic:m", tools, "SYS")
            result = agent.invoke({"messages": [{"role": "user", "content": "q"}]})
        assert [m.type for m in result["messages"]] == ["human", "ai"]
        assert "SELECT 42" in result["messages"][-1].content


class TestOpenAILoop:
    def test_tool_round_trip_and_usage_mapping(self):
        log = []
        tools = _make_echo_tools(log)
        scripted = [
            _FakeOAResponse(
                content=None,
                tool_calls=[_FakeOAToolCall("call_1", "run_query", '{"sql": "SELECT 3"}')],
                prompt_tokens=200,
                completion_tokens=15,
            ),
            _FakeOAResponse(
                content="```sql\nSELECT 3\n```",
                tool_calls=None,
                prompt_tokens=220,
                completion_tokens=8,
            ),
        ]

        def factory(*args, **kwargs):
            return _FakeOAClient(scripted, **kwargs)

        with patch("openai.OpenAI", factory):
            agent = create_deep_agent("openai:gpt-4o", tools, "SYS")
            result = agent.invoke({"messages": [{"role": "user", "content": "q"}]})

        assert log == [("run_query", "SELECT 3")]  # json args parsed
        msgs = result["messages"]
        assert [m.type for m in msgs] == ["human", "ai", "tool", "ai"]
        # OpenAI prompt/completion tokens mapped to input/output.
        assert msgs[1].response_metadata["usage"] == {
            "input_tokens": 200,
            "output_tokens": 15,
        }
        assert "SELECT 3" in msgs[-1].content

    def test_base_url_honored_for_openai_compatible_endpoints(self):
        tools = _make_echo_tools([])
        scripted = [_FakeOAResponse("done", None, 1, 1)]
        captured = {}

        def factory(*args, **kwargs):
            client = _FakeOAClient(scripted, **kwargs)
            captured["client"] = client
            return client

        with patch.dict(os.environ, {"OPENAI_BASE_URL": "http://localhost:11434/v1"}):
            with patch("openai.OpenAI", factory):
                agent = create_deep_agent("openai:llama3", tools, "SYS")
                agent.invoke({"messages": [{"role": "user", "content": "q"}]})

        assert captured["client"].init_kwargs.get("base_url") == "http://localhost:11434/v1"

    def test_siliconflow_qwen3_disables_thinking_by_default(self):
        scripted = [_FakeOAResponse("done", None, 1, 1)]
        captured = {}

        def factory(*args, **kwargs):
            client = _FakeOAClient(scripted, **kwargs)
            captured["client"] = client
            return client

        env = {
            "OPENAI_BASE_URL": "https://api.siliconflow.cn/v1",
            "TEXT2SQL_ENABLE_THINKING": "false",
        }
        with patch.dict(os.environ, env):
            with patch("openai.OpenAI", factory):
                agent = create_deep_agent("openai:Qwen/Qwen3-8B", [], "SYS")
                agent.invoke({"messages": [{"role": "user", "content": "q"}]})

        call = captured["client"].chat.completions.calls[0]
        assert call["extra_body"] == {"enable_thinking": False}

    def test_repeated_successful_tool_call_is_reused_and_allows_final_response(self):
        repeated_call = [_FakeOAToolCall("call_1", "run_query", '{"sql":"SELECT 1"}')]
        scripted = [
            _FakeOAResponse("", repeated_call, 10, 2),
            _FakeOAResponse(
                "",
                [_FakeOAToolCall("call_2", "run_query", '{"sql":"SELECT 1"}')],
                10,
                2,
            ),
            _FakeOAResponse("done", [], 10, 2),
        ]
        log = []

        with patch("openai.OpenAI", lambda *args, **kwargs: _FakeOAClient(scripted)):
            agent = create_deep_agent(
                "openai:gpt-test", _make_echo_tools(log), "SYS"
            )
            result = agent.invoke(
                {"messages": [{"role": "user", "content": "run it"}]}
            )

        assert log == [("run_query", "SELECT 1")]
        assert result["messages"][-1].type == "ai"
        assert result["messages"][-1].content == "done"
        assert result["messages"][-2].response_metadata["duplicate"] is True


class TestBackendSelection:
    def test_request_timeout_respects_remaining_budget_and_disables_retries(self, monkeypatch):
        from unittest.mock import Mock

        backend = agent_mod._Backend("test")
        backend._client = Mock()
        backend.request_budget = 4.0
        monkeypatch.setenv("TEXT2SQL_REQUEST_TIMEOUT", "30")

        backend._request_client()

        backend._client.with_options.assert_called_once_with(timeout=4.0, max_retries=0)

    def test_unknown_provider_raises(self):
        with pytest.raises(ValueError, match="Unsupported provider"):
            create_deep_agent("cohere:model", _make_echo_tools([]), "SYS")

    def test_default_provider_is_anthropic(self):
        scripted = [_FakeAnthropicResponse([_text_block("hi")], 1, 1)]
        patcher, _ = _patch_anthropic(scripted)
        with patcher:
            agent = create_deep_agent("just-a-model", _make_echo_tools([]), "SYS")
        assert isinstance(agent.backend, agent_mod._AnthropicBackend)
        assert agent.backend.model_name == "just-a-model"


class TestContextGuard:
    def test_truncates_oldest_tool_output(self):
        big = "x" * 4000
        messages = [
            HumanMessage(content="q"),
            AIMessage(content="", tool_calls=[{"id": "1", "name": "t", "args": {}}]),
            ToolMessage(content=big, name="t", tool_call_id="1"),
            AIMessage(content="", tool_calls=[{"id": "2", "name": "t", "args": {}}]),
            ToolMessage(content=big, name="t", tool_call_id="2"),
        ]
        agent_mod._apply_context_guard(messages, token_limit=500)
        # Oldest tool output truncated; the last two messages preserved.
        assert messages[2].content == agent_mod._TRUNCATED_STUB
        assert messages[4].content == big

    def test_no_op_under_budget(self):
        messages = [HumanMessage(content="hi"), ToolMessage(content="small", name="t", tool_call_id="1")]
        agent_mod._apply_context_guard(messages, token_limit=1_000_000)
        assert messages[1].content == "small"


@pytest.fixture
def sample_db_path():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    engine = create_engine("sqlite:///{}".format(path))
    with engine.connect() as conn:
        conn.execute(sql_text("CREATE TABLE customers (id INTEGER, name TEXT, revenue REAL)"))
        conn.execute(sql_text("INSERT INTO customers VALUES (1,'Alice',1000),(2,'Bob',1500)"))
        conn.commit()
    yield path
    os.unlink(path)


class TestTracePropagation:
    def test_usage_and_tool_calls_flow_into_trace(self, sample_db_path):
        from text2sql import TextSQL

        scripted = [
            _FakeAnthropicResponse(
                content=[
                    _tool_use_block("plan", "plan_query", {
                        "strategy": "direct", "reason": "Top customer from known fields",
                    }),
                    _tool_use_block("answer", "execute_sql", {
                        "sql": "SELECT name FROM customers ORDER BY revenue DESC LIMIT 1",
                        "purpose": "final",
                    })
                ],
                input_tokens=500,
                output_tokens=40,
            ),
        ]
        patcher, _ = _patch_anthropic(scripted)
        with patcher:
            engine = TextSQL(
                "sqlite:///{}".format(sample_db_path),
                model="anthropic:claude-sonnet-4-6",
                trace_file=None,
            )
            # Force tracing on for this assertion.
            from text2sql.observability.tracing import Tracer

            engine.generator.tracer = Tracer()
            result = engine.ask("Top customer by revenue?")

        assert result.success
        assert result.sql.startswith("SELECT")
        assert result.data == [{"name": "Bob"}]
        # One generation call contributes usage; the framework executes its SQL.
        assert result.input_tokens == 500
        assert result.output_tokens == 40
        trace = engine.generator.tracer.traces[-1]
        assert trace.total_tool_calls == 2
        assert trace.llm_iterations == 1
        assert trace.sql_attempts == 1
        assert trace.input_tokens == 500
        assert trace.output_tokens == 40
        assert all(call.llm_think_ms >= 0 for call in trace.tool_calls)


def _scripted_generation_run():
    """Generate SQL and let the framework execute it once."""
    return [
        _FakeAnthropicResponse(
            content=[
                _tool_use_block("plan", "plan_query", {
                    "strategy": "direct", "reason": "Top customer from known fields",
                }),
                _tool_use_block("answer", "execute_sql", {
                    "sql": "SELECT name FROM customers ORDER BY revenue DESC LIMIT 1",
                    "purpose": "final",
                })
            ],
            input_tokens=400,
            output_tokens=30,
        ),
    ]


class TestDatabaseTracing:
    def test_traces_and_tool_calls_written_to_db(self, sample_db_path):
        import json as _json

        from text2sql import TextSQL

        patcher, _ = _patch_anthropic(_scripted_generation_run())
        with patcher:
            engine = TextSQL(
                "sqlite:///{}".format(sample_db_path),
                model="anthropic:claude-sonnet-4-6",
                trace_to_db=True,
            )
            # Opting in must turn tracing on and hand the tracer the same Database.
            assert engine.tracer is not None
            assert engine.tracer._db is engine.db
            result = engine.ask("Top customer by revenue?")

        assert result.success

        # --- query-level summary row ---
        traces = engine.db.execute("SELECT * FROM text2sql_traces")
        assert len(traces) == 1
        row = traces[0]
        assert row["question"] == "Top customer by revenue?"
        assert row["final_sql"].startswith("SELECT name FROM customers")
        assert row["success"] == 1
        assert row["error"] is None
        assert row["total_tool_calls"] == 2
        assert row["sql_attempts"] == 1
        assert row["sql_errors"] == 0
        assert row["schema_queries"] == 0
        assert row["input_tokens"] == 400
        assert row["output_tokens"] == 30
        assert row["duration_seconds"] >= 0
        assert row["created_at"]
        trace_id = row["id"]
        assert trace_id

        # --- one row per individual tool call, in order ---
        calls = engine.db.execute(
            "SELECT * FROM text2sql_tool_calls ORDER BY sequence"
        )
        assert len(calls) == 2
        assert [c["trace_id"] for c in calls] == [trace_id, trace_id]
        assert [c["sequence"] for c in calls] == [0, 1]
        assert [c["name"] for c in calls] == ["plan_query", "execute_sql"]
        assert all(c["id"] for c in calls)

        # arguments are the tool's input, JSON-serialized
        args = [_json.loads(c["arguments"])["sql"] for c in calls if c["name"] == "execute_sql"]
        assert args == ["SELECT name FROM customers ORDER BY revenue DESC LIMIT 1"]

        # result is the tool's actual output
        assert "Bob" in calls[1]["result"]

    def test_tables_created_lazily_and_reused_across_engines(self, sample_db_path):
        """CREATE TABLE IF NOT EXISTS is idempotent; a second run appends."""
        from text2sql import TextSQL

        from text2sql.database.connection import Database

        # No trace tables exist until a query actually completes.
        probe_db = Database("sqlite:///{}".format(sample_db_path))
        before = {
            r["name"]
            for r in probe_db.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        assert not any(n.startswith("text2sql_") for n in before)
        probe_db.engine.dispose()

        for question in ("Top customer by revenue?", "And again?"):
            patcher, _ = _patch_anthropic(_scripted_generation_run())
            with patcher:
                engine = TextSQL(
                    "sqlite:///{}".format(sample_db_path),
                    model="anthropic:claude-sonnet-4-6",
                    trace_to_db=True,
                )
                # Lazy: nothing written at construction time.
                assert not engine.tracer._db_tables_ready
                engine.ask(question)
                assert engine.tracer._db_tables_ready

        assert len(engine.db.execute("SELECT * FROM text2sql_traces")) == 2
        assert len(engine.db.execute("SELECT * FROM text2sql_tool_calls")) == 4
        # Two distinct parent traces, one validated execution each.
        rows = engine.db.execute(
            "SELECT trace_id, COUNT(*) AS n FROM text2sql_tool_calls GROUP BY trace_id"
        )
        assert len(rows) == 2
        assert all(r["n"] == 2 for r in rows)

    def test_local_jsonl_by_default_and_explicitly_disabled(
        self, sample_db_path, tmp_path, monkeypatch
    ):
        from text2sql import TextSQL, Tracer

        monkeypatch.chdir(tmp_path)
        patcher, _ = _patch_anthropic([])
        with patcher:
            engine = TextSQL("sqlite:///{}".format(sample_db_path))
            disabled = TextSQL(
                "sqlite:///{}".format(sample_db_path), trace_mode="off"
            )
        assert str(engine.tracer.output_path) == ".text2sql/traces.jsonl"
        assert disabled.tracer is None
        engine.tracer.start_query("local trace")
        trace = engine.tracer.end_query("SELECT 1", success=True)
        stored = Tracer.load_traces(".text2sql/traces.jsonl")
        assert stored[0].trace_id == trace.trace_id
        names = engine.db.execute("SELECT name FROM sqlite_master WHERE type='table'")
        assert not any(n["name"].startswith("text2sql_") for n in names)

    def test_separate_trace_database_takes_precedence(self, sample_db_path, tmp_path):
        from text2sql import TextSQL

        trace_database_path = tmp_path / "control-plane.db"
        patcher, _ = _patch_anthropic([])
        with patcher:
            engine = TextSQL(
                "sqlite:///{}".format(sample_db_path),
                trace_database_url=f"sqlite:///{trace_database_path}",
            )
        engine.tracer.start_query("separate database")
        trace = engine.tracer.end_query("SELECT 1", success=True)

        rows = engine.trace_db.execute("SELECT id FROM text2sql_traces")
        assert rows == [{"id": trace.trace_id}]
        source_tables = engine.db.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )
        assert not any(row["name"].startswith("text2sql_") for row in source_tables)
        assert engine.tracer.output_path is None

    def test_write_failure_disables_db_tracing_without_raising(self, sample_db_path, caplog):
        """A read-only role (or any DB error) must degrade, never break .ask()."""
        import logging

        from text2sql.database.connection import Database
        from text2sql.observability.tracing import Tracer

        class _BoomEngine:
            def begin(self):
                raise RuntimeError("permission denied for table text2sql_traces")

        db = Database("sqlite:///{}".format(sample_db_path))
        db.engine.dispose()
        db.engine = _BoomEngine()
        tracer = Tracer(db=db)

        with caplog.at_level(logging.WARNING, logger="text2sql.observability.tracing"):
            tracer.start_query("q")
            tracer.record_tool_call("execute_sql", {"sql": "SELECT 1"}, "1")
            trace = tracer.end_query("SELECT 1", success=True)  # must not raise

            assert trace.success
            assert tracer._db_enabled is False
            assert "Database tracing disabled" in caplog.text

            # Permanently off: no retry, no second warning, no exception.
            caplog.clear()
            tracer.start_query("q2")
            tracer.end_query("SELECT 2", success=True)

        assert tracer._db_enabled is False
        assert "Database tracing disabled" not in caplog.text
        # The in-memory sink is unaffected.
        assert len(tracer.traces) == 2


# Agentic generation

def test_exploration_inspects_values_and_corrects_sql(library_db, monkeypatch):
    final_sql = (
        "SELECT book_title, synopsis, list_price FROM books "
        "WHERE synopsis LIKE '%白石历史%'"
    )
    backend = ScriptedBackend([
        plan("explore"),
        execute("columns", "PRAGMA table_info('books')"),
        ("", [{"id": "values", "name": "inspect_values", "args": {
            "table_name": "books", "columns": "synopsis",
        }}]),
        execute("bad", "SELECT missing_column FROM books WHERE synopsis LIKE '%白石历史%'", "final"),
        execute("answer", final_sql, "final"),
    ])
    monkeypatch.setattr("text2sql.agent.loop._get_backend", lambda model: backend)
    monkeypatch.delenv("TEXT2SQL_MAX_ITERATIONS", raising=False)
    engine = TextSQL(library_db, trace_mode="off")
    # Metadata may be supplied, but business values must be inspected on demand.
    monkeypatch.setattr(engine.db, "get_value_profiles", lambda schema: pytest.fail(
        "Unexpected business-data profiling"
    ))

    result = engine.ask("想了解古代史")

    assert result.success
    assert result.sql == final_sql
    assert result.data == [{
        "book_title": "历史读本", "synopsis": "白石历史选集上册", "list_price": 29.9,
    }]
    assert len(backend.calls) == 5
    assert result.tool_calls_made == 5
    assert [tool["name"] for tool in backend.calls[0][1]] == ["execute_sql", "inspect_values", "search_keywords"]
    assert backend.calls[0][2][0].content.startswith("想了解古代史\n")
    assert "`synopsis`" in backend.calls[0][2][0].content
    sample_output = backend.calls[3][2][-1].content
    assert "白石历史选集上册" in sample_output
    assert backend.calls[4][2][-1].content.startswith("SQL Error:")
    engine.db.engine.dispose()


def test_listing_uses_cached_metadata_without_exploratory_data_queries(library_db, monkeypatch):
    from unittest.mock import Mock

    sql = "SELECT book_title, list_price FROM books"
    backend = ScriptedBackend([
        finish("answer-1", sql), finish("answer-2", sql),
    ])
    monkeypatch.setattr("text2sql.agent.loop._get_backend", lambda model: backend)
    engine = TextSQL(library_db, trace_mode="off")
    metadata = Mock(wraps=engine.db.get_schema_summary)
    monkeypatch.setattr(engine.db, "get_schema_summary", metadata)
    monkeypatch.setattr(engine.db, "get_value_profiles", lambda schema: pytest.fail(
        "A listing must not trigger data profiling"
    ))
    queries = Mock(wraps=engine.db.execute)
    monkeypatch.setattr(engine.db, "execute", queries)

    for _ in range(2):
        result = engine.ask("你们都有啥图书")
        assert result.success
        assert len(result.data) == 2
        assert result.tool_calls_made == 2

    assert metadata.call_count == 1
    assert [call.args[0] for call in queries.call_args_list] == [sql, sql]
    assert "`book_title`" in backend.calls[0][2][0].content
    engine.db.engine.dispose()


@pytest.mark.parametrize("question, expected_rows", [
    ("你们都有啥图书", 1), ("前1本图书", 1),
])
def test_final_limit_is_preserved_without_question_keyword_rules(library_db, monkeypatch, question, expected_rows):
    sql = "SELECT book_title FROM books LIMIT 1;"
    backend = ScriptedBackend([
        finish("answer", sql),
    ])
    monkeypatch.setattr("text2sql.agent.loop._get_backend", lambda model: backend)
    engine = TextSQL(library_db, trace_mode="off")

    result = engine.ask(question)

    assert result.success
    assert len(result.data) == expected_rows
    assert result.sql == sql
    assert "仅用户要求限定结果数量时使用 LIMIT" in backend.calls[0][0]
    engine.db.engine.dispose()


def test_chat_preserves_context_and_resets_execution_cache(library_db, monkeypatch):
    first_sql = "SELECT book_title FROM books"
    second_sql = "SELECT book_title FROM books WHERE synopsis LIKE '%白石历史%'"
    backend = ScriptedBackend([
        finish("first", first_sql), finish("second", second_sql),
    ])
    monkeypatch.setattr("text2sql.agent.loop._get_backend", lambda model: backend)
    engine = TextSQL(library_db, trace_mode="off")

    first = engine.chat("有哪些读本")
    second = engine.chat("只看白石历史的", session_id=first.session_id)

    assert second.session_id == first.session_id
    assert second.data == [{"book_title": "历史读本"}]
    context = backend.calls[1][2][0].content
    assert "有哪些读本" in context
    assert "Current user question: 只看白石历史的" in context
    assert first_sql not in engine.generator.runtime.executions
    engine.db.engine.dispose()


@pytest.mark.parametrize("sql", [
    "DROP TABLE books",
    "WITH d AS (DELETE FROM books RETURNING *) SELECT * FROM d",
    "SELECT 1; DELETE FROM books",
    "PRAGMA writable_schema=ON",
])
def test_exploration_and_final_execution_keep_read_only_guards(library_db, monkeypatch, sql):
    backend = ScriptedBackend([
        finish("blocked", sql),
    ])
    monkeypatch.setattr("text2sql.agent.loop._get_backend", lambda model: backend)
    monkeypatch.setenv("TEXT2SQL_MAX_ITERATIONS", "1")
    engine = TextSQL(library_db, trace_mode="off")

    result = engine.ask("malicious query")

    assert not result.success
    assert "round limit" in result.error
    assert engine.generator.runtime.final_sql == ""
    assert engine.db.execute("SELECT COUNT(*) AS n FROM books") == [{"n": 2}]
    engine.db.engine.dispose()


def test_iteration_limit_during_schema_exploration_runs_keyword_fallback(library_db, monkeypatch):
    backend = ScriptedBackend([
        execute("schema", "PRAGMA table_info('books')"),
    ])
    monkeypatch.setattr("text2sql.agent.loop._get_backend", lambda model: backend)
    monkeypatch.setenv("TEXT2SQL_MAX_ITERATIONS", "1")
    engine = TextSQL(library_db, trace_mode="off")

    result = engine.ask("有历史读本吗")

    assert result.success
    assert "PRAGMA" not in result.sql
    assert [row["book_title"] for row in result.data] == ["历史读本"]
    assert "兜底" in result.commentary
    engine.db.engine.dispose()


def test_repeated_queries_run_new_fallback_without_promoting_sample(library_db, monkeypatch):
    sql = "SELECT book_title FROM books LIMIT 1"
    backend = ScriptedBackend([plan()] + [execute(str(index), sql) for index in range(7)])
    monkeypatch.setattr("text2sql.agent.loop._get_backend", lambda model: backend)
    monkeypatch.setenv("TEXT2SQL_MAX_ITERATIONS", "8")
    engine = TextSQL(library_db, trace_mode="off")

    result = engine.ask("你们都有啥图书")

    assert result.success
    assert result.sql != sql
    assert "LIMIT" not in result.sql
    assert "WHERE" in result.sql
    assert "兜底" in result.commentary
    assert result.data == []
    assert len(backend.calls) == 8
    engine.db.engine.dispose()


def test_total_deadline_stops_before_another_tool_call(library_db, monkeypatch):
    import time

    now = [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])

    class SlowBackend(ScriptedBackend):
        def generate(self, *args):
            now[0] = 121.0
            return super().generate(*args)

    backend = SlowBackend([execute("sample", "SELECT book_title FROM books")])
    monkeypatch.setattr("text2sql.agent.loop._get_backend", lambda model: backend)
    monkeypatch.setenv("TEXT2SQL_QUERY_TIMEOUT", "120")
    engine = TextSQL(library_db, trace_mode="off")

    result = engine.ask("读本怎么样")

    assert not result.success
    assert "time limit" in result.error
    assert engine.generator.runtime.executions == {}
    engine.db.engine.dispose()


# Query workflow

def add_category(db):
    with db.engine.begin() as connection:
        connection.execute(text("ALTER TABLE books ADD COLUMN genre TEXT"))
        connection.execute(text("UPDATE books SET genre = '图书'"))


def add_alias(db):
    with db.engine.begin() as connection:
        connection.execute(text("ALTER TABLE books ADD COLUMN book_alias TEXT"))
        connection.execute(text(
            "UPDATE books SET book_alias = '白石历史选集上册+精装版', "
            "edition = '精装版' WHERE book_title = '历史读本'"
        ))
        connection.execute(text(
            "UPDATE books SET book_alias = '诗歌选集上册', "
            "edition = '精装版' WHERE book_title = '诗歌读本'"
        ))


@pytest.fixture
def workflow(library_db):
    db = Database(library_db)
    runtime = ToolRuntime(question="想了解古代史")
    tools = {tool.__name__: tool for tool in make_workflow_tools(db, runtime)}
    yield db, runtime, tools
    db.engine.dispose()


def test_plan_required_before_any_sql(workflow, monkeypatch):
    db, runtime, tools = workflow
    execute = Mock(wraps=db.execute)
    monkeypatch.setattr(db, "execute", execute)

    result = tools["execute_sql"]("SELECT book_title FROM books", "final")

    assert result.startswith("Blocked:")
    execute.assert_not_called()
    assert not runtime.final_sql


def test_guessed_keywords_and_schema_queries_do_not_count_as_evidence(workflow):
    _, runtime, tools = workflow
    tools["plan_query"]("explore", "Find synopsis matching an intended use")
    tools["execute_sql"]("PRAGMA table_info('books')")
    sql = "SELECT book_title FROM books WHERE synopsis LIKE '%古代史%'"
    tools["execute_sql"](sql)

    result = tools["execute_sql"](sql, "final")

    assert result.startswith("Blocked:")
    assert runtime.evidence == {}
    assert runtime.final_sql == ""


def test_empty_inspection_cannot_unlock_final_query(workflow):
    _, runtime, tools = workflow
    tools["plan_query"]("explore", "Check actual stored vocabulary")

    result = tools["inspect_values"]("books", "edition")

    assert "No usable inspection values" in result
    assert runtime.evidence == {}
    assert tools["execute_sql"](
        "SELECT book_title FROM books WHERE edition LIKE '%史%'", "final",
    ).startswith("Blocked:")


def test_truncated_header_without_values_is_not_evidence(library_db):
    db = Database(library_db)
    runtime = ToolRuntime()
    tools = {tool.__name__: tool for tool in make_workflow_tools(db, runtime, preview_chars=100)}
    tools["plan_query"]("explore", "Need actual values")
    db.execute = lambda *args, **kwargs: [{"synopsis": "x" * 1000}]

    tools["inspect_values"]("books", "synopsis")

    assert runtime.evidence == {}
    db.engine.dispose()


@pytest.mark.parametrize("predicate", [
    "book_title LIKE '%传记%'",
    "book_title LIKE '%synopsis%'",
    "book_title LIKE '%传记%' /* WHERE synopsis = 'x' */",
])
def test_final_predicate_must_use_an_inspected_field(workflow, predicate):
    _, runtime, tools = workflow
    tools["plan_query"]("explore", "Check actual synopsis")
    tools["inspect_values"]("books", "synopsis")

    result = tools["execute_sql"](
        "SELECT book_title, synopsis FROM books WHERE " + predicate, "final",
    )

    assert result.startswith("Blocked:")
    assert not runtime.final_sql


def test_inspected_synopsis_unlock_a_final_history_query(workflow):
    _, runtime, tools = workflow
    tools["plan_query"]("explore", "Check actual synopsis")
    observation = tools["inspect_values"]("books", "synopsis")
    sql = "SELECT book_title, synopsis FROM books WHERE synopsis LIKE '%白石历史%'"

    result = tools["execute_sql"](sql, "final")

    assert "白石历史选集上册" in observation
    assert runtime.evidence == {"books": {"synopsis"}}
    assert "Final query accepted" in result
    assert runtime.final_sql == sql
    assert runtime.reusable_rows(sql, None) == [{
        "book_title": "历史读本", "synopsis": "白石历史选集上册",
    }]


def test_explore_cannot_downgrade_to_direct_to_skip_inspection(workflow):
    _, runtime, tools = workflow
    tools["plan_query"]("explore", "Need stored vocabulary")

    result = tools["plan_query"]("direct", "Skip evidence")

    assert result.startswith("Blocked:")
    assert runtime.strategy == "explore"


def test_explore_can_switch_to_direct_after_evidence_without_losing_guard(workflow):
    _, runtime, tools = workflow
    tools["plan_query"]("explore", "Need stored vocabulary")
    tools["inspect_values"]("books", "synopsis")

    result = tools["plan_query"]("direct", "Real candidates have been identified")

    assert result.startswith("Plan accepted: direct")
    assert "ready for final submission" in result
    assert runtime.strategy == "direct"
    assert runtime.requires_evidence
    assert tools["execute_sql"](
        "SELECT book_title FROM books WHERE book_title LIKE '%历史%'", "final",
    ).startswith("Blocked:")
    sql = "SELECT book_title FROM books WHERE synopsis LIKE '%白石历史%'"
    assert "Final query accepted" in tools["execute_sql"](sql, "final")


def test_empty_evidence_sets_cannot_unlock_strategy_switch(workflow):
    _, runtime, tools = workflow
    tools["plan_query"]("explore", "Need actual values")
    runtime.evidence = {"books": set()}

    assert not runtime.has_evidence
    assert tools["plan_query"]("direct", "Skip empty inspection").startswith("Blocked:")


def test_runtime_reset_clears_ready_state(workflow):
    _, runtime, tools = workflow
    tools["plan_query"]("explore", "Need actual values")
    tools["inspect_values"]("books", "synopsis")
    assert runtime.has_evidence and runtime.requires_evidence

    runtime.reset()

    assert not runtime.has_evidence
    assert not runtime.requires_evidence
    assert runtime.strategy is None
    assert runtime.empty_search_sql == ""


def test_verified_empty_search_can_finish_without_nonempty_samples(workflow):
    _, runtime, tools = workflow
    runtime.question = "有科学图书吗"
    tools["plan_query"]("explore", "Search the user's literal term")
    output = tools["search_keywords"]("books", "edition", '[["科学"]]')
    sql = runtime.empty_search_sql

    assert "0 rows returned" in output
    assert "Candidate search SQL" in output
    assert sql and not runtime.has_evidence
    assert tools["execute_sql"](
        "SELECT book_title FROM books WHERE edition LIKE '%其他%'", "final",
    ).startswith("Blocked:")
    assert "Final query accepted" in tools["execute_sql"](sql, "final")
    assert runtime.reusable_rows(sql, None) == []


def test_empty_search_still_enforces_read_only_guard(workflow):
    _, runtime, tools = workflow
    runtime.question = "科学"
    tools["plan_query"]("explore", "Search literal term")
    tools["search_keywords"]("books", "book_title", '[["科学"]]')

    assert tools["execute_sql"](
        runtime.empty_search_sql + "; DELETE FROM books", "final",
    ).startswith("Blocked:")
    assert not runtime.final_sql


def test_later_successful_search_clears_empty_completion_candidate(workflow):
    _, runtime, tools = workflow
    runtime.question = "科学或诗歌"
    tools["plan_query"]("explore", "Search literal terms")
    tools["search_keywords"]("books", "book_title", '[["科学"]]')
    assert runtime.empty_search_sql

    tools["search_keywords"]("books", "book_title", '[["诗歌"]]')

    assert runtime.empty_search_sql == ""


def test_observed_terms_do_not_enable_automatic_empty_completion(workflow):
    _, runtime, tools = workflow
    runtime.question = "有科学图书吗"
    tools["plan_query"]("explore", "Inspect vocabulary")
    tools["inspect_values"]("books", "synopsis")
    output = tools["search_keywords"]("books", "book_title", '[["诗歌典藏"]]')

    assert "0 rows returned" in output
    assert runtime.empty_search_sql == ""


def test_stalled_empty_science_search_returns_executed_empty_result(library_db, monkeypatch):
    search = ("", [{"id": "sciences", "name": "search_keywords", "args": {
        "table_name": "books", "columns": "book_title", "keyword_groups": '[["科学"]]',
    }}])
    inspection = ("", [{"id": "values", "name": "inspect_values", "args": {
        "table_name": "books", "columns": "book_title,synopsis",
    }}])
    backend = ScriptedBackend([search] + [inspection] * 7)
    monkeypatch.setattr("text2sql.agent.loop._get_backend", lambda model: backend)
    monkeypatch.setenv("TEXT2SQL_MAX_ITERATIONS", "8")
    engine = TextSQL(library_db, trace_mode="off")

    result = engine.ask("有科学类图书吗")

    assert result.success
    assert result.data == []
    assert "科学" in result.sql
    assert len(backend.calls) == 8
    assert "未找到匹配候选" in result.commentary
    assert engine.generator.runtime.final_sql == result.sql
    engine.db.engine.dispose()


def test_unknown_identifiers_cannot_be_used_for_inspection(workflow):
    db, runtime, tools = workflow
    tools["plan_query"]("explore", "Need actual values")
    assert tools["inspect_values"]("books", "synopsis; DROP TABLE books").startswith("Blocked:")
    assert not runtime.evidence
    assert db.execute("SELECT COUNT(*) AS n FROM books") == [{"n": 2}]


def test_text_only_final_is_rejected_then_model_can_submit(library_db, monkeypatch):
    sql = "SELECT book_title FROM books"
    backend = ScriptedBackend([(f"```sql\n{sql}\n```", []), finish("answer", sql)])
    monkeypatch.setattr("text2sql.agent.loop._get_backend", lambda model: backend)
    engine = TextSQL(library_db, trace_mode="off")

    result = engine.ask("有哪些图书")

    assert result.success
    assert "No final query accepted" in backend.calls[1][2][-1].content
    assert len(result.data) == 2
    engine.db.engine.dispose()


@pytest.mark.parametrize("predicate", [
    "genre = '历史'",
    '"genre" = \'历史\'',
    "p.genre = '历史' /* synopsis = 'invented' */",
])
def test_nonexistent_inferred_category_forces_exploration(workflow, predicate):
    db, runtime, tools = workflow
    add_category(db)
    tools["plan_query"]("direct", "Assume category describes the intended use")

    result = tools["execute_sql"](
        "SELECT book_title FROM books AS p WHERE " + predicate, "final",
    )

    assert result.startswith("Blocked:")
    assert "books.genre = '历史'" in result
    assert runtime.strategy == "explore"
    assert not runtime.final_sql
    assert tools["plan_query"]("direct", "Skip inspection").startswith("Blocked:")
    tools["inspect_values"]("books", "book_title")
    corrected = "SELECT book_title FROM books WHERE book_title LIKE '%历史%'"
    assert "Final query accepted" in tools["execute_sql"](corrected, "final")


def test_explicit_nonexistent_value_can_return_an_empty_answer(workflow):
    db, runtime, tools = workflow
    add_category(db)
    runtime.question = "查询 genre 为历史的图书"
    tools["plan_query"]("direct", "User explicitly specified the category value")

    result = tools["execute_sql"](
        "SELECT book_title FROM books WHERE genre = '历史'", "final",
    )

    assert "Final query accepted" in result
    assert runtime.strategy == "direct"


def test_existing_values_in_empty_combination_are_not_invented(workflow):
    db, runtime, tools = workflow
    add_category(db)
    tools["plan_query"]("direct", "Find a specific book at a specified price")

    result = tools["execute_sql"](
        "SELECT book_title FROM books "
        "WHERE genre = '图书' AND book_title = '历史读本' AND list_price = 1", "final",
    )

    assert "Final query accepted" in result


def test_wrong_direct_plan_is_repaired_using_book_titles(library_db, monkeypatch):
    db = Database(library_db)
    add_category(db)
    db.engine.dispose()
    bad = "SELECT book_title FROM books WHERE genre = '历史'"
    corrected = "SELECT book_title FROM books WHERE book_title LIKE '%历史%'"
    backend = ScriptedBackend([
        finish("wrong-category", bad),
        ("", [{"id": "names", "name": "inspect_values", "args": {
            "table_name": "books", "columns": "genre, book_title",
        }}]),
        execute("answer", corrected, "final"),
    ])
    monkeypatch.setattr("text2sql.agent.loop._get_backend", lambda model: backend)
    engine = TextSQL(library_db, trace_mode="off")

    result = engine.ask("想了解古代史")

    assert result.success
    assert result.sql == corrected
    assert result.data == [{"book_title": "历史读本"}]
    assert "inferred filter values do not exist" in backend.calls[1][2][-1].content
    assert "图书" in backend.calls[2][2][-1].content
    engine.db.engine.dispose()


@pytest.mark.parametrize("extra", ["", " OR edition = '精装版'"])
def test_entity_in_alias_cannot_be_submitted_as_internal_name(workflow, extra):
    db, runtime, tools = workflow
    add_alias(db)
    runtime.question = "白石历史选集上册+精装版，这个咋样"
    tools["plan_query"]("direct", "Named book")

    result = tools["execute_sql"](
        "SELECT book_title FROM books "
        "WHERE book_title = '白石历史选集上册+精装版'" + extra, "final",
    )

    assert result.startswith("Blocked:")
    assert "exactly matches books.book_alias" in result
    assert not runtime.final_sql
    assert runtime.strategy == "direct"
    corrected = (
        "SELECT book_title FROM books "
        "WHERE book_alias = '白石历史选集上册+精装版'"
    )
    assert "Final query accepted" in tools["execute_sql"](corrected, "final")
    assert runtime.reusable_rows(corrected, None) == [{"book_title": "历史读本"}]


def test_explicit_field_constraint_is_not_reinterpreted_as_alias(workflow):
    db, runtime, tools = workflow
    add_alias(db)
    runtime.question = "查询 book_title 等于白石历史选集上册+精装版的记录"
    tools["plan_query"]("direct", "Explicit field constraint")
    sql = (
        "SELECT book_title FROM books "
        "WHERE book_title = '白石历史选集上册+精装版'"
    )

    assert "Final query accepted" in tools["execute_sql"](sql, "final")
    assert runtime.reusable_rows(sql, None) == []


def test_model_repairs_alias_lookup_without_returning_shared_edition_books(library_db, monkeypatch):
    db = Database(library_db)
    add_alias(db)
    db.engine.dispose()
    bad = (
        "SELECT book_title FROM books WHERE "
        "book_title = '白石历史选集上册+精装版' OR edition = '精装版'"
    )
    corrected = (
        "SELECT book_title FROM books "
        "WHERE book_alias = '白石历史选集上册+精装版'"
    )
    backend = ScriptedBackend([finish("wrong-name", bad), execute("alias", corrected, "final")])
    monkeypatch.setattr("text2sql.agent.loop._get_backend", lambda model: backend)
    engine = TextSQL(library_db, trace_mode="off")

    result = engine.ask("白石历史选集上册+精装版，这个咋样")

    assert result.success
    assert result.sql == corrected
    assert result.data == [{"book_title": "历史读本"}]
    assert "books.book_alias" in backend.calls[1][2][-1].content
    engine.db.engine.dispose()


@pytest.mark.parametrize("term", ["白石历史选集上册+精装版", "白石历史选集上册"])
def test_like_lookup_on_wrong_name_field_requires_alias(workflow, term):
    db, runtime, tools = workflow
    add_alias(db)
    runtime.question = term + "，这个咋样"
    tools["plan_query"]("direct", "Named book")
    bad = f"SELECT book_title FROM books WHERE book_title LIKE '%{term}%'"

    result = tools["execute_sql"](bad, "final")

    assert result.startswith("Blocked:")
    assert "same LIKE pattern in books.book_alias" in result
    assert not runtime.final_sql
    corrected = f"SELECT book_title FROM books WHERE book_alias LIKE '%{term}%'"
    assert "Final query accepted" in tools["execute_sql"](corrected, "final")
    assert runtime.reusable_rows(corrected, None) == [{"book_title": "历史读本"}]


def test_explicit_like_field_constraint_still_allows_no_matches(workflow):
    db, runtime, tools = workflow
    add_alias(db)
    runtime.question = "book_title 包含白石历史选集上册"
    tools["plan_query"]("direct", "Explicit field filter")
    sql = "SELECT book_title FROM books WHERE book_title LIKE '%白石历史选集上册%'"

    assert "Final query accepted" in tools["execute_sql"](sql, "final")
    assert runtime.reusable_rows(sql, None) == []


def test_like_alias_repair_preserves_requested_specifications(library_db, monkeypatch):
    db = Database(library_db)
    add_alias(db)
    db.engine.dispose()
    bad = (
        "SELECT book_title FROM books "
        "WHERE book_title LIKE '%白石历史选集上册%' AND list_price < 30"
    )
    corrected = bad.replace("book_title LIKE", "book_alias LIKE")
    backend = ScriptedBackend([finish("wrong-like", bad), execute("alias", corrected, "final")])
    monkeypatch.setattr("text2sql.agent.loop._get_backend", lambda model: backend)
    engine = TextSQL(library_db, trace_mode="off")

    result = engine.ask("白石历史选集上册，价格低于30元的")

    assert result.success
    assert result.sql == corrected
    assert result.data == [{"book_title": "历史读本"}]
    engine.db.engine.dispose()


def test_name_or_alias_like_query_is_already_grounded(workflow):
    db, runtime, tools = workflow
    add_alias(db)
    runtime.question = "白石历史选集上册，这个咋样"
    tools["plan_query"]("direct", "Search alternate identity fields")
    sql = (
        "SELECT book_title FROM books WHERE "
        "(book_title LIKE '%白石历史选集上册%' OR book_alias LIKE '%白石历史选集上册%') "
        "AND list_price < 30"
    )

    assert "Final query accepted" in tools["execute_sql"](sql, "final")
    assert runtime.reusable_rows(sql, None) == [{"book_title": "历史读本"}]


def test_five_valid_inspection_fields_are_bounded_instead_of_rejected(workflow, monkeypatch):
    db, runtime, tools = workflow
    add_alias(db)
    tools["plan_query"]("explore", "Find named book")
    execute_db = Mock(wraps=db.execute)
    monkeypatch.setattr(db, "execute", execute_db)

    result = tools["inspect_values"](
        "books", "book_alias,book_title,edition,list_price,synopsis",
    )

    assert not result.startswith("Blocked:")
    assert "白石历史选集上册+精装版" in result
    assert "Skipped (not inspected): synopsis" in result
    assert len(execute_db.call_args_list) == 4
    assert runtime.evidence == {"books": {
        "book_alias", "book_title", "edition", "list_price",
    }}
    assert "Do not repeat the same inspection" in result


def test_extra_inspection_fields_are_validated_before_truncation(workflow):
    db, runtime, tools = workflow
    add_alias(db)
    tools["plan_query"]("explore", "Find named book")

    result = tools["inspect_values"](
        "books", "book_alias,book_title,edition,list_price,missing_column",
    )

    assert result.startswith("Blocked:")
    assert not runtime.evidence


def test_oversized_inspection_can_proceed_to_final_entity_query(library_db, monkeypatch):
    db = Database(library_db)
    add_alias(db)
    db.engine.dispose()
    sql = (
        "SELECT book_title, book_alias FROM books "
        "WHERE book_alias = '白石历史选集上册+精装版'"
    )
    backend = ScriptedBackend([
        plan("explore"),
        ("", [{"id": "five-fields", "name": "inspect_values", "args": {
            "table_name": "books",
            "columns": "book_alias,book_title,edition,list_price,synopsis",
        }}]),
        execute("answer", sql, "final"),
    ])
    monkeypatch.setattr("text2sql.agent.loop._get_backend", lambda model: backend)
    engine = TextSQL(library_db, trace_mode="off")

    result = engine.ask("白石历史选集上册+精装版，这个咋样")

    assert result.success
    assert result.sql == sql
    assert len(result.data) == 1
    assert "Skipped (not inspected): synopsis" in backend.calls[2][2][-1].content
    engine.db.engine.dispose()


def test_unverified_poetry_anthology_equality_requires_keyword_search(workflow):
    _, runtime, tools = workflow
    runtime.question = "想找一本诗歌选集"
    tools["plan_query"]("direct", "Assume phrase is a book name")

    result = tools["execute_sql"](
        "SELECT book_title FROM books WHERE book_title = '诗歌选集'", "final",
    )

    assert result.startswith("Blocked:")
    assert "search_keywords" in result
    assert not runtime.final_sql
    found = tools["search_keywords"]("books", "book_title,synopsis", '[["诗歌"]]')
    assert "诗歌读本" in found
    sql = "SELECT book_title FROM books WHERE book_title LIKE '%诗歌%'"
    assert "Final query accepted" in tools["execute_sql"](sql, "final")


def test_keyword_groups_combine_fields_and_alternatives(workflow):
    _, runtime, tools = workflow
    runtime.question = "诗歌选集或典藏"
    tools["plan_query"]("explore", "Find poetry anthology candidates")

    result = tools["search_keywords"](
        "books", "book_title,synopsis", '[["诗歌"], ["选集", "典藏"]]',
    )

    assert "诗歌读本 | 诗歌典藏" in result
    assert "历史读本 | 白石历史选集上册" not in result
    assert runtime.evidence == {"books": {"book_title", "synopsis"}}
    assert runtime.keyword_search_attempted
    assert not runtime.final_sql


def test_keyword_search_escapes_wildcards_and_quotes(workflow):
    db, runtime, tools = workflow
    runtime.question = "% _ x' OR 1=1 --"
    tools["plan_query"]("direct", "Literal keyword search")

    result = tools["search_keywords"](
        "books", "book_title", '[["%", "_", "x\u0027 OR 1=1 --"]]',
    )

    assert "0 rows returned" in result
    assert not runtime.evidence
    assert db.execute("SELECT COUNT(*) AS n FROM books") == [{"n": 2}]


@pytest.mark.parametrize("groups", ['{}', '[]', '[[]]', '[[1]]', '[[""]]', 'not json'])
def test_keyword_search_rejects_invalid_groups_without_execution(workflow, groups, monkeypatch):
    db, _, tools = workflow
    tools["plan_query"]("direct", "Keyword query")
    execute_db = Mock(wraps=db.execute)
    monkeypatch.setattr(db, "execute", execute_db)

    assert tools["search_keywords"]("books", "book_title", groups).startswith("Blocked:")
    execute_db.assert_not_called()


def test_keyword_search_requires_plan_and_real_fields(workflow):
    _, _, tools = workflow
    assert tools["search_keywords"]("books", "book_title", '[["诗歌"]]').startswith("Blocked:")
    tools["plan_query"]("direct", "Keyword query")
    assert tools["search_keywords"](
        "books", "book_title; DROP TABLE books", '[["诗歌"]]',
    ).startswith("Blocked:")


def test_keyword_tool_can_ground_an_exploration_final(library_db, monkeypatch):
    sql = "SELECT book_title FROM books WHERE synopsis LIKE '%诗歌%'"
    backend = ScriptedBackend([
        plan("explore"),
        ("", [{"id": "keywords", "name": "search_keywords", "args": {
            "table_name": "books", "columns": "book_title,synopsis",
            "keyword_groups": '[["诗歌"]]',
        }}]),
        execute("answer", sql, "final"),
    ])
    monkeypatch.setattr("text2sql.agent.loop._get_backend", lambda model: backend)
    engine = TextSQL(library_db, trace_mode="off")

    result = engine.ask("想找一本诗歌选集")

    assert result.success
    assert result.data == [{"book_title": "诗歌读本"}]
    assert result.sql == sql
    engine.db.engine.dispose()


def test_follow_up_series_keyword_search_keeps_poetry_subject(library_db, monkeypatch):
    db = Database(library_db)
    with db.engine.begin() as connection:
        connection.execute(text(
            "INSERT INTO books VALUES "
            "('青松集诗歌典藏', '诗歌选集', '', 20), ('青松集历史读本', '历史选集', '', 20)"
        ))
    db.engine.dispose()
    first_sql = "SELECT book_title FROM books WHERE book_title LIKE '%诗歌%' AND list_price <= 20"
    follow_sql = (
        "SELECT book_title FROM books WHERE book_title LIKE '%青松集%' "
        "AND book_title LIKE '%诗歌%' AND list_price <= 20"
    )
    def search(groups):
        return "", [{"id": "keywords", "name": "search_keywords", "args": {
            "table_name": "books", "columns": "book_title,synopsis", "keyword_groups": groups,
        }}]
    backend = ScriptedBackend([
        plan("explore"), search('[["诗歌"]]'), execute("poetry", first_sql, "final"),
        plan("explore"), search('[["青松集"], ["诗歌"]]'), execute("series", follow_sql, "final"),
    ])
    monkeypatch.setattr("text2sql.agent.loop._get_backend", lambda model: backend)
    engine = TextSQL(library_db, trace_mode="off")

    first = engine.chat("想找一本诗歌选集，20元以内")
    follow = engine.chat("青松集的", session_id=first.session_id)

    assert first.success and follow.success
    assert follow.data == [{"book_title": "青松集诗歌典藏"}]
    assert "想找一本诗歌选集，20元以内" in backend.calls[3][2][0].content
    assert follow.sql == follow_sql
    engine.db.engine.dispose()


def test_unverified_translation_and_six_fields_return_real_values(workflow):
    db, runtime, tools = workflow
    add_alias(db)
    add_category(db)
    runtime.question = "想找一本诗文选集"
    tools["plan_query"]("explore", "Find anthology candidates")

    result = tools["search_keywords"](
        "books", "book_alias,book_title,genre,synopsis,list_price,edition",
        '[["verse anthology"]]',
    )

    assert not result.startswith("Blocked:")
    assert "No keyword filter was executed" in result
    assert "Recovered literal user phrase '文选集'" not in result
    assert "诗歌读本" in result
    assert "Skipped: list_price, edition" in result
    assert "诗歌读本" in runtime.observed_values
    corrected = tools["search_keywords"]("books", "book_title,synopsis", '[["诗歌"]]')
    assert "诗歌读本 | 诗歌典藏" in corrected
    assert "Candidate search SQL" in corrected


def test_literal_missing_vocabulary_triggers_inspection_in_explore(workflow):
    _, runtime, tools = workflow
    runtime.question = "想找一本诗文选集"
    tools["plan_query"]("explore", "Unknown stored vocabulary")

    result = tools["search_keywords"]("books", "book_title,synopsis", '[["诗文"]]')

    assert "0 rows returned" in result
    assert "Do not repeat the same keyword query" in result
    assert "诗歌典藏" in result
    assert runtime.evidence == {"books": {"book_title", "synopsis"}}


def test_six_field_translation_trace_can_recover_without_repeating(library_db, monkeypatch):
    db = Database(library_db)
    add_alias(db)
    add_category(db)
    db.engine.dispose()
    def search(groups, columns):
        return "", [{"id": "search", "name": "search_keywords", "args": {
            "table_name": "books", "columns": columns, "keyword_groups": groups,
        }}]
    sql = "SELECT book_title FROM books WHERE book_title LIKE '%诗歌%'"
    backend = ScriptedBackend([
        plan("explore"),
        search('[["verse anthology"]]',
               "book_alias,book_title,genre,synopsis,list_price,edition"),
        search('[["诗歌"]]', "book_title,synopsis"),
        execute("answer", sql, "final"),
    ])
    monkeypatch.setattr("text2sql.agent.loop._get_backend", lambda model: backend)
    engine = TextSQL(library_db, trace_mode="off")

    result = engine.ask("想找一本诗文选集")

    assert result.success
    assert result.data == [{"book_title": "诗歌读本"}]
    assert "No keyword filter was executed" in backend.calls[2][2][-1].content
    engine.db.engine.dispose()


def test_search_then_direct_plan_can_submit_within_four_rounds(library_db, monkeypatch):
    sql = "SELECT book_title FROM books WHERE book_title LIKE '%诗歌%'"
    backend = ScriptedBackend([
        plan("explore"),
        ("", [{"id": "search", "name": "search_keywords", "args": {
            "table_name": "books", "columns": "book_title,synopsis",
            "keyword_groups": '[["诗歌"]]',
        }}]),
        plan("direct"),
        execute("answer", sql, "final"),
    ])
    monkeypatch.setattr("text2sql.agent.loop._get_backend", lambda model: backend)
    monkeypatch.setenv("TEXT2SQL_MAX_ITERATIONS", "4")
    engine = TextSQL(library_db, trace_mode="off")

    result = engine.ask("想找一本诗歌选集")

    assert result.success
    assert result.sql == sql
    assert result.data == [{"book_title": "诗歌读本"}]
    assert "ready for final submission" in backend.calls[3][2][-1].content
    engine.db.engine.dispose()


def test_repeated_plan_refreshes_ready_state_instead_of_reusing_stale_output(library_db, monkeypatch):
    sql = "SELECT book_title FROM books WHERE synopsis LIKE '%诗歌%'"
    backend = ScriptedBackend([
        plan("explore"),
        ("", [{"id": "values", "name": "inspect_values", "args": {
            "table_name": "books", "columns": "synopsis",
        }}]),
        plan("explore"),
        execute("answer", sql, "final"),
    ])
    monkeypatch.setattr("text2sql.agent.loop._get_backend", lambda model: backend)
    engine = TextSQL(library_db, trace_mode="off")

    result = engine.ask("想找一本诗歌选集")

    assert result.success
    assert "ready for final submission" in backend.calls[3][2][-1].content
    assert not backend.calls[3][2][-1].response_metadata["duplicate"]
    engine.db.engine.dispose()


def test_sampled_popularity_label_cannot_narrow_verse_anthology_results(workflow):
    db, runtime, tools = workflow
    add_alias(db)
    with db.engine.begin() as connection:
        connection.execute(text(
            "UPDATE books SET book_alias = '经典诗文选集+插图版' WHERE book_title = '历史读本'"
        ))
        connection.execute(text(
            "UPDATE books SET book_alias = '诗文选集基础篇' WHERE book_title = '诗歌读本'"
        ))
    runtime.question = "想找一本诗文选集"
    tools["plan_query"]("explore", "Find verse anthology books")
    tools["inspect_values"]("books", "book_title,book_alias")
    tools["plan_query"]("direct", "Observed candidate vocabulary")
    sql = (
        "SELECT book_title, book_alias FROM books "
        "WHERE book_title LIKE '%经典诗文选集%' OR book_alias LIKE '%经典诗文选集%'"
    )

    result = tools["execute_sql"](sql, "final")

    assert "Final query accepted" in result
    assert "Removed unrequested name expansions" in result
    assert "%经典诗文选集%" not in runtime.final_sql
    assert "%诗文选集%" in runtime.final_sql
    assert len(runtime.reusable_rows(runtime.final_sql, None)) == 2


@pytest.mark.parametrize("question,term", [
    ("想找一本经典诗文选集", "经典诗文选集"),
    ("经典的，诗文选集", "经典诗文选集"),
    ("白石历史选集上册+精装版，这个咋样", "白石历史选集上册+精装版"),
])
def test_explicit_name_modifiers_are_preserved(question, term):
    runtime = ToolRuntime(question=question)
    sql = f"SELECT book_title FROM books WHERE book_alias LIKE '%{term}%'"
    assert _remove_unrequested_name_expansions(sql, runtime) == (sql, [])


def test_verified_sql_history_does_not_authorize_a_modifier_user_never_said():
    runtime = ToolRuntime(question="诗文选集", search_context=(
        "Turn 1 user question: 想找一本诗文选集\n"
        "Turn 1 verified SQL: SELECT * FROM books WHERE book_alias LIKE '%经典诗文选集%'\n"
        "Current user question: 诗文选集"
    ))
    sql = "SELECT book_title FROM books WHERE book_alias LIKE '%经典诗文选集%'"
    fixed, changes = _remove_unrequested_name_expansions(sql, runtime)
    assert "LIKE '%诗文选集%'" in fixed
    assert changes


def test_modifier_removal_preserves_other_constraints_literals_and_comments():
    runtime = ToolRuntime(question="想找一本诗文选集，20元以内，160页")
    sql = (
        "SELECT 'book_alias LIKE ''%经典诗文选集%''' AS description, book_title "
        "FROM books WHERE book_alias LIKE '%经典诗文选集%' "
        "AND list_price <= 20 AND page_count = 160 /* book_alias LIKE '%经典诗文选集%' */"
    )
    fixed, changes = _remove_unrequested_name_expansions(sql, runtime)
    assert len(changes) == 1
    assert "WHERE book_alias LIKE '%诗文选集%' AND list_price <= 20 AND page_count = 160" in fixed
    assert "'book_alias LIKE ''%经典诗文选集%'''" in fixed
    assert "/* book_alias LIKE '%经典诗文选集%' */" in fixed


def test_keyword_search_ignores_simple_nonexistent_fields_and_accepts_json_array(workflow):
    _, runtime, tools = workflow
    runtime.question = "想找一本诗歌选集"
    tools["plan_query"]("explore", "Find anthology candidates")

    result = tools["search_keywords"]("books", "book_title,synopsis,description", [["诗歌"]])

    assert "Ignored nonexistent fields: description" in result
    assert "诗歌读本" in result
    assert "Candidate search SQL" in result
    assert "description" not in runtime.evidence["books"]


def test_invalid_fields_and_english_terms_recover_in_same_tool_call(workflow):
    db, runtime, tools = workflow
    add_alias(db)
    with db.engine.begin() as connection:
        connection.execute(text("UPDATE books SET book_alias = '经典诗文选集+插图版'"))
    runtime.question = "想找一本诗文选集"
    tools["plan_query"]("explore", "Find verse candidates")

    result = tools["search_keywords"](
        "books", "book_title,book_alias,synopsis,description",
        '[["verse"], ["anthology"], ["book"]]',
    )

    assert "Recovered literal user phrase '诗文选集'" in result
    assert "Ignored nonexistent fields: description" in result
    assert "Candidate search SQL" in result
    assert "No unverified keyword filter was executed" in result
    assert runtime.keyword_search_attempted
    assert runtime.has_evidence
    assert not runtime.final_sql


def test_recoverable_first_question_can_finish_in_two_model_rounds(library_db, monkeypatch):
    db = Database(library_db)
    add_alias(db)
    with db.engine.begin() as connection:
        connection.execute(text("UPDATE books SET book_alias = '经典诗文选集+插图版'"))
    db.engine.dispose()
    sql = "SELECT book_title, book_alias, list_price FROM books WHERE book_alias LIKE '%诗文选集%'"
    search_call = {"id": "search", "name": "search_keywords", "args": {
        "table_name": "books", "columns": "book_title,book_alias,synopsis,description",
        "keyword_groups": '[["verse"], ["anthology"]]',
    }}
    backend = ScriptedBackend([
        ("", plan("explore")[1] + [search_call]), execute("answer", sql, "final"),
    ])
    monkeypatch.setattr("text2sql.agent.loop._get_backend", lambda model: backend)
    monkeypatch.setenv("TEXT2SQL_MAX_ITERATIONS", "2")
    engine = TextSQL(library_db, trace_mode="off")

    result = engine.ask("想找一本诗文选集")

    assert result.success
    assert len(result.data) == 2
    assert result.sql == sql
    assert len(backend.calls) == 2
    assert "Recovered literal user phrase '诗文选集'" in backend.calls[1][2][-1].content
    engine.db.engine.dispose()


def test_generator_direct_listing_needs_no_model_planning_call(library_db, monkeypatch):
    sql = "SELECT book_title, list_price FROM books"
    backend = ScriptedBackend([execute("answer", sql, "final")])
    monkeypatch.setattr("text2sql.agent.loop._get_backend", lambda model: backend)
    monkeypatch.setenv("TEXT2SQL_MAX_ITERATIONS", "1")
    engine = TextSQL(library_db, trace_mode="off")

    result = engine.ask("有哪些图书")

    assert result.success
    assert len(result.data) == 2
    assert result.tool_calls_made == 1
    assert "plan_query" not in [tool["name"] for tool in backend.calls[0][1]]
    engine.db.engine.dispose()


def test_generator_keyword_search_establishes_state_without_model_planning(library_db, monkeypatch):
    sql = "SELECT book_title FROM books WHERE synopsis LIKE '%诗歌%'"
    backend = ScriptedBackend([
        ("", [{"id": "keywords", "name": "search_keywords", "args": {
            "table_name": "books", "columns": "book_title,synopsis",
            "keyword_groups": '[["诗歌"]]',
        }}]),
        execute("answer", sql, "final"),
    ])
    monkeypatch.setattr("text2sql.agent.loop._get_backend", lambda model: backend)
    monkeypatch.setenv("TEXT2SQL_MAX_ITERATIONS", "2")
    engine = TextSQL(library_db, trace_mode="off")

    result = engine.ask("想找一本诗歌选集")

    assert result.success
    assert result.data == [{"book_title": "诗歌读本"}]
    assert engine.generator.runtime.requires_evidence
    assert "plan_query" not in [tool["name"] for tool in backend.calls[0][1]]
    assert len(backend.calls[0][0]) < 2000
    engine.db.engine.dispose()


# Keyword fallback

@pytest.fixture
def botany_db(tmp_path):
    db = Database(f"sqlite:///{tmp_path / 'botany.db'}")
    with db.engine.begin() as conn:
        conn.execute(text(
            "CREATE TABLE books (book_code TEXT, book_title TEXT, book_alias TEXT, "
            "category TEXT, description TEXT, keywords TEXT, list_price REAL)"
        ))
        records = [dict(code=str(index), name=f"植物手册 {index}" if index < 70 else "自然图鉴",
                        alias="", category="图书", description="", tags="" if index < 70 else "植物图解手册",
                        price=20) for index in range(135)]
        records += [dict(code="craft", name="手工图解", alias="", category="图书", description="",
                         tags="", price=10),
                    dict(code="history", name="历史", alias="", category="图书", description="", tags="", price=5)]
        conn.execute(text("INSERT INTO books VALUES (:code,:name,:alias,:category,:description,:tags,:price)"), records)
    yield db
    db.engine.dispose()


def test_literal_terms_recover_chinese_series_and_do_not_translate():
    terms = literal_terms("有植物图解图书吗，青松集的", {"botany", "植物图解图书", "青松集"})
    assert {"植物", "图解", "青松集"} <= set(terms)
    assert "botany" not in terms
    assert "青" not in terms


def test_fallback_or_covers_all_botany_rows_including_sixth_field(botany_db):
    runtime = ToolRuntime(question="有植物图解图书吗", keyword_terms={"植物", "图解", "图书"},
                          keyword_tables={"books"})

    output = complete_keyword_fallback(botany_db, runtime, botany_db.get_schema_summary())
    rows = botany_db.execute(runtime.final_sql)

    assert output and "Final query accepted" in output
    assert {str(index) for index in range(135)} <= {row["book_code"] for row in rows}
    assert "history" not in {row["book_code"] for row in rows}
    assert "keywords" in runtime.final_sql
    assert all("list_price" in row for row in rows)
    assert " OR " in runtime.final_sql
    assert "LIMIT" not in runtime.final_sql
    assert runtime.executions[runtime.final_sql].truncated
    assert runtime.reusable_rows(runtime.final_sql, None) is None


def test_missing_parenthesis_repetitions_finish_with_generated_sql(botany_db, monkeypatch):
    search = ("", [{"id": "search", "name": "search_keywords", "args": {
        "table_name": "books", "columns": "book_title,book_alias",
        "keyword_groups": '[["植物","图解","图书"]]',
    }}])
    broken = "SELECT book_title FROM books WHERE (book_title LIKE '%植物%'"
    backend = ScriptedBackend([search] + [execute(str(index), broken, "final") for index in range(7)])
    monkeypatch.setattr("text2sql.agent.loop._get_backend", lambda model: backend)
    monkeypatch.setenv("TEXT2SQL_MAX_ITERATIONS", "8")
    engine = TextSQL(botany_db.connection_string, trace_mode="off")

    result = engine.ask("有植物图解图书吗")

    assert result.success
    assert result.sql != broken
    assert {str(index) for index in range(135)} <= {row["book_code"] for row in result.data}
    assert len(backend.calls) == 8
    assert "候选" in result.commentary
    engine.db.engine.dispose()


def test_contextual_fallback_recovers_candidates_and_discloses_scope(botany_db):
    runtime = ToolRuntime(question="有植物图解图书吗", search_context="Earlier question: 手工的图书")
    output = complete_keyword_fallback(botany_db, runtime, botany_db.get_schema_summary())
    assert output and runtime.final_sql
    rows = botany_db.execute(runtime.final_sql)
    assert {str(i) for i in range(135)} <= {row["book_code"] for row in rows}
    assert "未保证保留历史" in runtime.fallback_commentary


@pytest.fixture
def reading_db(tmp_path):
    db = Database(f"sqlite:///{tmp_path / 'reading.db'}")
    with db.engine.begin() as conn:
        conn.execute(text(
            "CREATE TABLE books (book_title TEXT, book_alias TEXT, list_price REAL, page_count INTEGER)"
        ))
        conn.execute(text(
            "INSERT INTO books VALUES "
            "('科普图解文集-上', '科普选集入门篇', 13, NULL),"
            "('科普图解文集-下', '科普选集入门篇', 13, NULL),"
            "('阅读文集', '科普选集上册', 10, 320),"
            "('历史文集', '历史选集入门篇', 20, 320),"
            "('手工文集', '折纸', 10, NULL)"
        ))
    yield db
    db.engine.dispose()


@pytest.mark.parametrize("contextual", [False, True])
def test_round_limit_recovers_reading_anthology_candidates(reading_db, monkeypatch, contextual):
    search = ("", [{"id": "search", "name": "search_keywords", "args": {
        "table_name": "books", "columns": "book_title,book_alias",
        "keyword_groups": [["科普选集", "科普选集入门篇", "入门篇"]],
    }}])
    # Replay the log: the model repeats an empty lookup with the wrong name
    # field and an incorrect page count inherited from an earlier turn.
    blocked_sql = (
        "SELECT book_title, book_alias FROM books "
        "WHERE book_title LIKE '%科普选集入门篇%' AND page_count = 10"
    )
    backend = ScriptedBackend([search] + [execute(str(i), blocked_sql, "final") for i in range(7)])
    monkeypatch.setattr("text2sql.agent.loop._get_backend", lambda model: backend)
    monkeypatch.setenv("TEXT2SQL_MAX_ITERATIONS", "8")
    engine = TextSQL(reading_db.connection_string, trace_mode="off")
    try:
        context = {"turns": [{
            "question": "320页的图书", "sql": "SELECT book_title FROM books WHERE page_count = 10",
        }]} if contextual else None
        result = engine.chat("有没有科普选集入门篇", conversation_context=context)
        assert result.success
        assert {"科普图解文集-上", "科普图解文集-下"} <= {row["book_title"] for row in result.data}
        assert "手工文集" not in {row["book_title"] for row in result.data}
        assert [row["book_alias"] for row in result.data[:2]] == ["科普选集入门篇"] * 2
        assert "兜底" in result.commentary and "候选" in result.commentary
        assert " OR " in result.sql
        assert ("未保证保留历史" in result.commentary) == contextual
        assert len(backend.calls) == 8
    finally:
        engine.db.engine.dispose()


def test_literal_terms_split_compound_reading_name_without_domain_dictionary():
    assert {"科普", "入门", "门篇"} <= set(literal_terms("有没有科普选集入门篇", set()))


def test_stalled_chat_recovers_candidates_after_previous_query(botany_db, monkeypatch):
    previous = "SELECT book_title FROM books WHERE book_code = 'craft'"
    backend = ScriptedBackend([execute("previous", previous, "final")] + [("", [])] * 12)
    monkeypatch.setattr("text2sql.agent.loop._get_backend", lambda model: backend)
    monkeypatch.setenv("TEXT2SQL_MAX_ITERATIONS", "8")
    engine = TextSQL(botany_db.connection_string, trace_mode="off")
    try:
        first = engine.chat("手工的图书")
        result = engine.chat("植物的还有吗", session_id=first.session_id)
        assert result.success
        assert engine.generator.runtime.fallback_sql == result.sql
        assert "未保证保留历史" in result.commentary
    finally:
        engine.db.engine.dispose()


def test_fallback_does_not_retrieve_model_invented_keywords(botany_db):
    runtime = ToolRuntime(question="有科学吗", keyword_terms={"植物", "botany"}, keyword_tables={"books"})

    complete_keyword_fallback(botany_db, runtime, botany_db.get_schema_summary())

    assert "'植物'" not in runtime.final_sql
    assert "'botany'" not in runtime.final_sql
    assert botany_db.execute(runtime.final_sql) == []


def test_generated_fallback_is_read_only_and_quotes_literal_values(botany_db):
    runtime = ToolRuntime(question="O'Reilly 植物", keyword_terms={"O'Reilly"})
    with patch("text2sql.agent.fallback._is_read_only", return_value=False):
        assert complete_keyword_fallback(botany_db, runtime, botany_db.get_schema_summary()) is None
    assert not runtime.final_sql
    complete_keyword_fallback(botany_db, runtime, botany_db.get_schema_summary())
    assert "DELETE" not in runtime.final_sql
    assert botany_db.execute("SELECT COUNT(*) AS n FROM books") == [{"n": 137}]


def test_runtime_reset_does_not_inherit_fallback_terms_or_tables():
    runtime = ToolRuntime(question="有植物吗", keyword_terms={"植物"}, keyword_tables={"books"},
                          fallback_attempted=True, fallback_sql="SELECT 1", fallback_commentary="fallback")
    runtime.reset()
    assert not runtime.keyword_terms and not runtime.keyword_tables
    assert not runtime.fallback_attempted and not runtime.fallback_sql and not runtime.fallback_commentary


def test_common_literal_prefix_is_kept_when_compound_has_no_match(botany_db):
    with botany_db.engine.begin() as conn:
        conn.execute(text("DELETE FROM books WHERE book_code IN ('craft', 'history')"))
        conn.execute(text("UPDATE books SET keywords = ''"))
        conn.execute(text("UPDATE books SET book_title = '植物手册'"))
    runtime = ToolRuntime(question="有植物图解图书吗", keyword_terms={"植物图解图书"})

    complete_keyword_fallback(botany_db, runtime, botany_db.get_schema_summary())

    assert len(botany_db.execute(runtime.final_sql)) == 135


@pytest.mark.parametrize("question,expected_alias", [
    ("有没有科普选集入门篇", "科普选集入门篇"),
    ("有没有不存在的独特书名", None),
    ("猫", None),
])
def test_round_cap_always_attempts_fallback_without_keyword_tools(reading_db, monkeypatch, question, expected_alias):
    backend = ScriptedBackend([execute(str(i), "PRAGMA table_info('books')") for i in range(5)])
    monkeypatch.setattr("text2sql.agent.loop._get_backend", lambda model: backend)
    monkeypatch.setenv("TEXT2SQL_MAX_ITERATIONS", "5")
    engine = TextSQL(reading_db.connection_string, trace_mode="off")
    try:
        with patch("text2sql.pipeline.generate.complete_keyword_fallback", wraps=complete_keyword_fallback) as fallback:
            result = engine.ask(question)
        assert result.success
        assert len(backend.calls) == 5 and result.iterations == 5
        fallback.assert_called_once()
        assert engine.generator.runtime.keyword_terms == set()
        assert "兜底" in result.commentary
        if expected_alias:
            assert result.data[0]["book_alias"] == expected_alias
        else:
            assert result.data == []
            assert "未找到匹配候选" in result.commentary
    finally:
        engine.db.engine.dispose()
