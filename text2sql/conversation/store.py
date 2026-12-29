"""Session storage interfaces and the default in-memory implementation."""

from __future__ import annotations

from copy import deepcopy
from threading import RLock

from text2sql.conversation.models import Conversation


class MemorySessionStore:
    """Thread-safe process-local conversation storage."""

    def __init__(self):
        self._conversations: dict[str, Conversation] = {}
        self._lock = RLock()

    def create(self) -> Conversation:
        conversation = Conversation()
        with self._lock:
            self._conversations[conversation.conversation_id] = conversation
        return deepcopy(conversation)

    def get(self, conversation_id: str) -> Conversation | None:
        with self._lock:
            value = self._conversations.get(conversation_id)
            return deepcopy(value) if value else None

    def save(self, conversation: Conversation) -> None:
        with self._lock:
            self._conversations[conversation.conversation_id] = deepcopy(conversation)

    def delete(self, conversation_id: str) -> None:
        with self._lock:
            self._conversations.pop(conversation_id, None)
