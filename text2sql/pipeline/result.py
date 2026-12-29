"""Public query result model and serialization helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from typing import Optional


@dataclass
class SQLResult:
    """Result of a text-to-SQL query."""

    question: str
    sql: str
    data: list = field(default_factory=list)
    error: Optional[str] = None
    commentary: str = ""
    tool_calls_made: int = 0
    iterations: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    session_id: Optional[str] = None
    turn_id: Optional[str] = None
    resolved_question: str = ""
    conversation_context: str = ""

    @property
    def success(self) -> bool:
        return self.error is None and self.sql != ""

    def __str__(self) -> str:
        if self.error:
            return f"Error: {self.error}\nSQL: {self.sql}"
        return f"SQL: {self.sql}\n({len(self.data)} rows)"

    def to_dict(self) -> dict:
        """Return a JSON-safe result suitable for an agent tool response."""
        return {
            "question": self.question,
            "sql": self.sql,
            "data": json_safe(self.data),
            "error": self.error,
            "commentary": self.commentary,
            "success": self.success,
            "tool_calls_made": self.tool_calls_made,
            "iterations": self.iterations,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "session_id": self.session_id,
            "turn_id": self.turn_id,
            "resolved_question": self.resolved_question,
            "conversation_context": self.conversation_context,
        }


def normalize_sql(sql: str) -> str:
    """Normalize harmless boundary differences for execution-cache lookups."""
    return sql.strip().rstrip(";").strip()


def json_safe(value):
    """Convert common database values to provider-friendly JSON values."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return str(value)
