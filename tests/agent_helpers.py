"""Scripted model responses and database fixtures shared by agent tests."""

from copy import deepcopy

import pytest
from sqlalchemy import text

from text2sql.database.connection import Database


class ScriptedBackend:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def generate(self, system_prompt, tool_schemas, messages):
        self.calls.append((system_prompt, tool_schemas, deepcopy(messages)))
        content, calls = next(self.responses)
        return content, calls, {"input_tokens": 10, "output_tokens": 5}


def execute(call_id, sql, purpose="explore"):
    return "", [{"id": call_id, "name": "execute_sql", "args": {"sql": sql, "purpose": purpose}}]


def plan(strategy="direct"):
    return "", [{"id": "plan", "name": "plan_query", "args": {
        "strategy": strategy, "reason": "Inspect capability values" if strategy == "explore" else "Known entity fields",
    }}]


def finish(call_id, sql):
    return "", plan()[1] + execute(call_id, sql, "final")[1]


@pytest.fixture
def library_db(tmp_path):
    url = f"sqlite:///{tmp_path / 'books.db'}"
    db = Database(url)
    with db.engine.begin() as connection:
        connection.execute(text(
            "CREATE TABLE books (book_title TEXT, synopsis TEXT, "
            "edition TEXT, list_price REAL)"
        ))
        connection.execute(text(
            "INSERT INTO books VALUES "
            "('历史读本', '白石历史选集上册', '', 29.9), "
            "('诗歌读本', '诗歌典藏', '', 15.0)"
        ))
    yield url
    db.engine.dispose()
