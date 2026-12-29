"""Per-query mutable state shared by SQL tools and the result assembler."""

from __future__ import annotations

from dataclasses import dataclass, field

from text2sql.pipeline.result import normalize_sql


@dataclass
class ExecutionRecord:
    sql: str
    rows: list[dict]
    truncated: bool = False


@dataclass
class ToolRuntime:
    """Own execution records without hiding state on function attributes."""

    executions: dict[str, ExecutionRecord] = field(default_factory=dict)
    strategy: str | None = None
    requires_evidence: bool = False
    evidence: dict[str, set[str]] = field(default_factory=dict)
    final_sql: str = ""
    question: str = ""
    keyword_search_attempted: bool = False
    empty_search_sql: str = ""
    keyword_tables: set[str] = field(default_factory=set)
    keyword_terms: set[str] = field(default_factory=set)
    fallback_sql: str = ""
    fallback_commentary: str = ""
    fallback_attempted: bool = False
    unsafe_sql_attempted: bool = False
    search_context: str = ""
    observed_values: set[str] = field(default_factory=set)

    def reset(self) -> None:
        self.executions.clear()
        self.strategy = None
        self.requires_evidence = False
        self.evidence.clear()
        self.final_sql = ""
        self.question = ""
        self.keyword_search_attempted = False
        self.empty_search_sql = ""
        self.keyword_tables.clear()
        self.keyword_terms.clear()
        self.fallback_sql = ""
        self.fallback_commentary = ""
        self.fallback_attempted = False
        self.unsafe_sql_attempted = False
        self.search_context = ""
        self.observed_values.clear()

    @property
    def has_evidence(self) -> bool:
        """Whether at least one real field value has been shown this question."""
        return any(self.evidence.values())

    def record(self, sql: str, rows: list[dict], truncated: bool) -> None:
        self.executions[normalize_sql(sql)] = ExecutionRecord(sql, rows, truncated)

    def reusable_rows(self, sql: str, max_rows: int | None) -> list[dict] | None:
        record = self.executions.get(normalize_sql(sql))
        if record is None:
            return None
        if record.truncated and (max_rows is None or max_rows > len(record.rows)):
            return None
        return record.rows if max_rows is None else record.rows[:max_rows]
