"""Deterministic helpers shared by multi-turn tests."""

from __future__ import annotations

from threading import RLock

from text2sql.conversation.store import MemorySessionStore
from text2sql.core import TextSQL
from text2sql.database.connection import Database
from text2sql.pipeline.result import SQLResult


class RecordingGenerator:
    def __init__(self, db: Database | None = None):
        self.db = db
        self.calls = []

    def ask(self, question, max_rows=None, contextual_question=None):
        context = contextual_question or question
        self.calls.append((question, context, max_rows))
        sql = self._sql_for(question, context)
        data = self.db.execute(sql, max_rows=max_rows) if self.db else [{"value": 1}]
        return SQLResult(question=question, sql=sql, data=data)

    @staticmethod
    def _sql_for(question: str, context: str) -> str:
        base = (
            "SELECT genre, COUNT(*) AS book_count FROM books{where} "
            "GROUP BY genre ORDER BY genre"
        )
        if "再加上文学类" in question:
            where = " WHERE genre IN ('历史类', '文学类')"
        elif "改成文学类" in question:
            where = " WHERE genre = '文学类'"
        elif "只看历史类" in question or (
            "历史类" in question and "不限制" not in question
        ):
            where = " WHERE genre = '历史类'"
        else:
            where = ""
        return base.format(where=where)


def make_test_engine(db: Database | None = None) -> TextSQL:
    engine = TextSQL.__new__(TextSQL)
    engine.generator = RecordingGenerator(db)
    engine.session_store = MemorySessionStore()
    engine._query_lock = RLock()
    return engine
