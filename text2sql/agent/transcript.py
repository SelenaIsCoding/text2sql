"""Interpret an agent transcript and record its observability data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from text2sql.observability.tracing import Tracer


@dataclass
class TranscriptSummary:
    tool_calls: int = 0
    llm_calls: int = 0
    duplicate_tool_calls: int = 0
    empty_result_calls: int = 0


class TranscriptAnalyzer:
    """Collect call statistics and tracing events from provider-neutral messages."""

    def __init__(self, tracer: Tracer | None = None):
        self.tracer = tracer

    def analyze(self, messages: list[Any]) -> TranscriptSummary:
        summary = TranscriptSummary()
        args_by_id: dict[str, dict] = {}
        last_ai_timestamp = (
            self.tracer._current.start_time
            if self.tracer and self.tracer._current
            else 0.0
        )
        last_event_timestamp = last_ai_timestamp

        for message in messages:
            metadata = getattr(message, "response_metadata", {}) or {}
            timestamp = metadata.get("timestamp", 0)
            usage = metadata.get("usage", {})
            if usage and self.tracer:
                self.tracer.record_token_usage(
                    usage.get("input_tokens", 0), usage.get("output_tokens", 0)
                )

            tool_calls = getattr(message, "tool_calls", None) or []
            if tool_calls:
                summary.llm_calls += 1
                self._record_reasoning(getattr(message, "content", ""))
                for call in tool_calls:
                    summary.tool_calls += 1
                    args_by_id[call["id"]] = call.get("args", {})
                if timestamp:
                    last_ai_timestamp = timestamp
            elif getattr(message, "type", None) == "ai":
                summary.llm_calls += 1
                self._record_reasoning(getattr(message, "content", ""))
                if timestamp:
                    last_ai_timestamp = timestamp

            if hasattr(message, "name") and hasattr(message, "tool_call_id"):
                content = str(getattr(message, "content", ""))
                tool_metadata = getattr(message, "response_metadata", {}) or {}
                if tool_metadata.get("duplicate"):
                    summary.duplicate_tool_calls += 1
                if "0 rows returned" in content:
                    summary.empty_result_calls += 1
                args = args_by_id.get(message.tool_call_id, {})
                if self.tracer:
                    llm_ms = max(
                        0.0, round((last_ai_timestamp - last_event_timestamp) * 1000, 1)
                    )
                    self.tracer.record_tool_call(
                        message.name,
                        args,
                        content,
                        timestamp=tool_metadata.get("timestamp"),
                        execution_ms=tool_metadata.get("execution_ms"),
                        llm_think_ms=llm_ms,
                    )
                last_event_timestamp = tool_metadata.get("timestamp", last_event_timestamp)

        return summary

    def _record_reasoning(self, content: Any) -> None:
        if not self.tracer:
            return
        text = self._text(content)
        if text.strip():
            self.tracer.record_reasoning(text)

    @staticmethod
    def _text(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return " ".join(
                block.get("text", "")
                for block in content
                if isinstance(block, dict) and block.get("type") == "text"
            )
        return str(content)
