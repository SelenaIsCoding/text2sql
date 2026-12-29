"""text2sql - Text-to-SQL with tool-based schema retrieval and a native agent loop."""

from text2sql.core import TextSQL
from text2sql.database.connection import Database
from text2sql.pipeline.result import SQLResult
from text2sql.observability.tracing import Tracer
from text2sql.observability.trace_reader import TraceReader
from text2sql.conversation import Conversation, ConversationTurn, MemorySessionStore

__version__ = "0.5.0"
__all__ = [
    "TextSQL", "Database", "SQLResult", "Tracer", "TraceReader",
    "Conversation", "ConversationTurn", "MemorySessionStore",
]
