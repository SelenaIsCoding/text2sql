"""Structured JSONL logging for every Text-to-SQL pipeline step."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import threading
import uuid

from text2sql.pipeline.result import json_safe


class StepLogger:
    """Append bounded, JSON-safe pipeline events to a JSONL file."""

    def __init__(self, path: str | Path, max_output_chars: int = 20_000):
        self.path = Path(path)
        self.max_output_chars = max_output_chars
        self._lock = threading.Lock()

    def start(self, question: str) -> str:
        query_id = str(uuid.uuid4())
        self.record(query_id, "query.received", {"question": question})
        return query_id

    def record(self, query_id: str, step: str, output) -> None:
        safe_output = json_safe(output)
        encoded = json.dumps(safe_output, ensure_ascii=False, default=str)
        truncated = len(encoded) > self.max_output_chars
        if truncated:
            safe_output = {
                "preview": encoded[: self.max_output_chars],
                "truncated": True,
                "original_chars": len(encoded),
            }
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "query_id": query_id,
            "step": step,
            "output": safe_output,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")


class TerminalStepPrinter:
    """Print pipeline events to a terminal without polluting normal stdout."""

    def __init__(self, stream=None):
        self.stream = stream or sys.stderr

    def record(self, step: str, output) -> None:
        safe_output = json_safe(output)
        if isinstance(safe_output, str):
            rendered = safe_output
        else:
            rendered = json.dumps(
                safe_output, ensure_ascii=False, indent=2, default=str
            )
        print(f"\n[text2sql] {step}", file=self.stream)
        print(rendered, file=self.stream, flush=True)
