"""Serializable conversation models."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any
import uuid


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class ConversationTurn:
    question: str
    resolved_question: str
    sql: str = ""
    error: str | None = None
    turn_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: str = field(default_factory=_now)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ConversationTurn":
        return cls(
            question=str(value.get("question", "")),
            resolved_question=str(
                value.get("resolved_question") or value.get("question", "")
            ),
            sql=str(value.get("sql", "")),
            error=value.get("error"),
            turn_id=str(value.get("turn_id") or uuid.uuid4()),
            created_at=str(value.get("created_at") or _now()),
        )


@dataclass
class Conversation:
    conversation_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    turns: list[ConversationTurn] = field(default_factory=list)
    created_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)

    def append(self, turn: ConversationTurn) -> None:
        self.turns.append(turn)
        self.updated_at = _now()

    def to_dict(self) -> dict[str, Any]:
        return {
            "conversation_id": self.conversation_id,
            "turns": [turn.to_dict() for turn in self.turns],
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Conversation":
        raw_turns = value.get("turns", [])
        if not isinstance(raw_turns, list):
            raise ValueError("conversation_context.turns must be a list")
        return cls(
            conversation_id=str(value.get("conversation_id") or uuid.uuid4()),
            turns=[ConversationTurn.from_dict(turn) for turn in raw_turns],
            created_at=str(value.get("created_at") or _now()),
            updated_at=str(value.get("updated_at") or _now()),
        )
