"""Main entry point — the TextSQL class."""

from __future__ import annotations

from threading import RLock

from text2sql.database.connection import Database
from text2sql.pipeline.generate import SQLGenerator
from text2sql.pipeline.result import SQLResult
from text2sql.observability.tracing import Tracer
from text2sql.conversation.context import (
    build_contextual_question,
    context_to_json,
    parse_conversation_context,
)
from text2sql.conversation.models import ConversationTurn
from text2sql.conversation.store import MemorySessionStore


class TextSQL:
    """
    Ask your database questions in plain English.

    A native tool-calling agent gives the LLM pre-loaded tools to explore your
    schema, write SQL, execute it, and self-correct. It talks directly to the
    Anthropic or OpenAI SDK.

    Usage:
        engine = TextSQL("sqlite:///mydb.db")
        result = engine.ask("Top 5 customers by revenue?")
        print(result.sql)
        print(result.data)

    With instructions + tracing:
        engine = TextSQL(
            "postgresql://...",
            instructions="Revenue = net revenue after refunds.",
            trace_file="traces/queries.jsonl",
        )

    Auto-sync traces to the dashboard:
        engine = TextSQL(
            "sqlite:///mydb.db",
            api_key="t2s_live_abc123..."
        )

    Store traces in your own database (no separate service or connection string —
    reuses the connection above and writes to ``text2sql_traces`` and
    ``text2sql_tool_calls``, created on first write):
        engine = TextSQL(
            "postgresql://...",
            trace_to_db=True,
        )

    Traces default to ``.text2sql/traces.jsonl``. Disable persistence explicitly:
        engine = TextSQL("sqlite:///mydb.db", trace_mode="off")

    Analyze traces for schema and example recommendations:
        report = engine.analyze()
        for rec in report.schema_recommendations:
            print(rec.table, rec.column, rec.suggested_name)
    """

    def __init__(
        self,
        connection_string: str,
        model: str = "anthropic:claude-sonnet-4-6",
        instructions: str | None = None,
        metadata_hint: str | None = None,
        trace_file: str | None = None,
        api_key: str | None = None,
        api_url: str | None = None,
        trace_to_db: bool = False,
        trace_mode: str = "auto",
        trace_database_url: str | None = None,
        preview_rows: int = 100,
        preview_chars: int = 12_000,
        step_log_file: str | None = None,
        print_steps: bool = False,
        session_store=None,
    ):
        if trace_mode not in {"auto", "local", "database", "off"}:
            raise ValueError("trace_mode must be 'auto', 'local', 'database', or 'off'")
        if trace_mode == "off" and (
            trace_file or trace_to_db or trace_database_url or api_key
        ):
            raise ValueError("trace_mode='off' cannot be combined with a trace sink")
        self.db = Database(connection_string)
        self.trace_db = Database(trace_database_url) if trace_database_url else None

        # With no explicit database sink, traces default to local JSONL. Passing
        # an explicit trace_file together with database mode enables both sinks.
        resolved_db = self.trace_db
        if resolved_db is None and (trace_to_db or trace_mode == "database"):
            resolved_db = self.db
        resolved_trace_file = trace_file
        if resolved_trace_file is None and (
            trace_mode == "local" or (trace_mode == "auto" and resolved_db is None)
        ):
            resolved_trace_file = ".text2sql/traces.jsonl"

        if trace_mode != "off" and (resolved_trace_file or api_key or resolved_db):
            self.tracer = Tracer(
                output_path=resolved_trace_file,
                api_key=api_key,
                api_url=api_url,
                db=resolved_db,
            )
        else:
            self.tracer = None

        self.generator = SQLGenerator(
            db=self.db,
            model=model,
            instructions=instructions,
            custom_metadata=metadata_hint,
            tracer=self.tracer,
            preview_rows=preview_rows,
            preview_chars=preview_chars,
            step_log_file=step_log_file,
            print_steps=print_steps,
        )
        self.session_store = session_store or MemorySessionStore()
        # SQLGenerator currently owns per-query mutable runtime and trace state.
        # Serialize calls until those internals become request-scoped.
        self._query_lock = RLock()


    def ask(self, question: str, max_rows: int | None = None) -> SQLResult:
        """Ask a natural language question. Returns SQL and results.

        Args:
            max_rows: Max rows to return in the result. If None, returns all rows.
                     This controls the final result only — the LLM still sees a
                     preview during exploration/testing.
        """
        with self._query_lock:
            return self.generator.ask(question, max_rows=max_rows)

    def chat(
        self,
        question: str,
        session_id: str | None = None,
        conversation_context: str | dict | list | None = None,
        max_rows: int | None = None,
    ) -> SQLResult:
        """Ask a multi-turn question using stored or caller-supplied context.

        ``session_id`` selects state in the configured session store. A missing
        id creates a new stored conversation. ``conversation_context`` is the
        portable, stateless alternative. The two modes are mutually exclusive.
        """
        if session_id and conversation_context is not None:
            raise ValueError(
                "session_id and conversation_context cannot be used together"
            )

        # Keep retrieval, generation, and persistence atomic. This also avoids
        # lost turns when callers concurrently continue the same session.
        with self._query_lock:
            return self._chat_locked(
                question, session_id, conversation_context, max_rows
            )

    def _chat_locked(
        self,
        question: str,
        session_id: str | None,
        conversation_context: str | dict | list | None,
        max_rows: int | None,
    ) -> SQLResult:
        """Run ``chat`` while the engine request lock is held."""

        # 多轮入口：读取调用方携带的上下文，或通过 session_id 读取服务端会话。
        stateless = conversation_context is not None
        if stateless:
            conversation = parse_conversation_context(conversation_context)
        elif session_id:
            conversation = self.session_store.get(session_id)
            if conversation is None:
                raise ValueError(f"Unknown session_id: {session_id}")
        else:
            conversation = self.session_store.create()

        # 将历史问题和成功 SQL 拼入本轮输入；条件的继承、替换和移除由模型理解。
        contextual_question = build_contextual_question(question, conversation)
        result = self.generator.ask(
            question,
            max_rows=max_rows,
            contextual_question=contextual_question,
        )

        # 保存本轮问题、SQL 和错误，不保存查询数据行，避免业务数据进入后续会话上下文。
        turn = ConversationTurn(
            question=question,
            # Store the compact user turn. The expanded prompt is returned on
            # the result, but persisting it would recursively duplicate the
            # full history on every subsequent turn.
            resolved_question=question,
            sql=result.sql,
            error=result.error,
        )
        conversation.append(turn)
        if not stateless:
            self.session_store.save(conversation)

        result.session_id = None if stateless else conversation.conversation_id
        result.turn_id = turn.turn_id
        result.resolved_question = contextual_question
        result.conversation_context = context_to_json(conversation)
        return result

    def clear_session(self, session_id: str) -> None:
        """Delete a stored conversation."""
        self.session_store.delete(session_id)

    def as_tool(
        self,
        name: str = "query_database",
        description: str | None = None,
        max_rows: int = 100,
    ):
        """Expose this engine as a framework-neutral callable agent tool.

        The returned function has a typed signature and a JSON-serializable
        dictionary result, so most tool registries can consume it directly or
        wrap it with their native tool decorator.
        """
        engine = self

        def query_database(
            question: str,
            session_id: str = "",
            conversation_context: str = "",
        ) -> dict:
            """Answer a database question, optionally continuing a conversation.

            Pass the previous session_id for server-side state, or pass the
            previous conversation_context JSON for stateless state. Never pass
            both. Omit both to start a new stored conversation.
            """
            # Preserve compatibility with lightweight wrappers/tests that
            # construct an engine-like object exposing only ``ask``.
            if not hasattr(engine, "session_store"):
                if session_id or conversation_context:
                    raise ValueError("This engine does not support conversation state")
                return engine.ask(question, max_rows=max_rows).to_dict()
            return engine.chat(
                question,
                session_id=session_id or None,
                conversation_context=conversation_context or None,
                max_rows=max_rows,
            ).to_dict()

        query_database.__name__ = name
        query_database.__doc__ = description or (
            "Answer a natural-language analytics question using the connected "
            "database. Returns verified read-only SQL, rows, and error metadata."
        )
        return query_database

    def analyze(self, trace_file: str | None = None):
        """Analyze traces and produce schema + example recommendations.

        Args:
            trace_file: Path to a JSONL trace file. If None, uses traces from
                       the current session (requires tracing to be enabled).

        Returns:
            AnalysisReport with schema recommendations and failure patterns.
        """
        from text2sql.observability.analyze import AnalysisEngine

        if trace_file:
            traces = Tracer.load_traces(trace_file)
        elif self.tracer:
            traces = self.tracer.traces
        else:
            from text2sql.observability.models import AnalysisReport
            return AnalysisReport(
                summary="No traces available. Enable tracing with trace_file= "
                        "or pass a trace file to analyze()."
            )

        engine = AnalysisEngine(
            db=self.db,
            traces=traces,
        )
        return engine.run()

    def trace_summary(self) -> dict:
        """Aggregate trace stats across all queries in this session."""
        if not self.tracer:
            return {"error": "Tracing not enabled. Pass trace_file= to TextSQL()."}
        return self.tracer.summary()
