"""Conversation APIs, session storage, and context serialization."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from text2sql.conversation.context import (
    build_contextual_question,
    context_to_json,
    parse_conversation_context,
)
from text2sql.conversation.models import Conversation, ConversationTurn
from text2sql.conversation.store import MemorySessionStore
from text2sql.core import TextSQL
from text2sql.pipeline.result import SQLResult


# Conversation

class FakeGenerator:
    def __init__(self):
        self.calls = []

    def ask(self, question, max_rows=None, contextual_question=None):
        self.calls.append((question, contextual_question, max_rows))
        return SQLResult(question=question, sql="SELECT 1", data=[{"value": 1}])


def make_engine():
    engine = TextSQL.__new__(TextSQL)
    engine.generator = FakeGenerator()
    engine.session_store = MemorySessionStore()
    from threading import RLock
    engine._query_lock = RLock()
    return engine


def test_stateful_chat_creates_and_reuses_session():
    engine = make_engine()
    first = engine.chat("按主题统计数量")
    second = engine.chat("只看南馆", session_id=first.session_id)

    assert first.session_id
    assert second.session_id == first.session_id
    assert "按主题统计数量" in second.resolved_question
    assert "Current user question: 只看南馆" in second.resolved_question
    stored = engine.session_store.get(first.session_id)
    assert len(stored.turns) == 2


def test_stateless_chat_round_trip_does_not_write_store():
    engine = make_engine()
    initial = json.dumps({"turns": [{"question": "所有客户", "sql": "SELECT name FROM customers"}]})
    result = engine.chat("只看北馆", conversation_context=initial)

    assert result.session_id is None
    assert "所有客户" in result.resolved_question
    assert len(json.loads(result.conversation_context)["turns"]) == 2


def test_context_modes_are_mutually_exclusive():
    engine = make_engine()
    with pytest.raises(ValueError, match="cannot be used together"):
        engine.chat("q", session_id="s", conversation_context="{}")


def test_unknown_session_is_rejected():
    engine = make_engine()
    with pytest.raises(ValueError, match="Unknown session_id"):
        engine.chat("q", session_id="missing")


def test_context_parser_accepts_turn_list_and_rejects_bad_json():
    conversation = parse_conversation_context('[{"question":"q"}]')
    assert conversation.turns[0].resolved_question == "q"
    with pytest.raises(ValueError, match="valid JSON"):
        parse_conversation_context("not json")


def test_as_tool_exposes_both_context_modes():
    engine = make_engine()
    tool = TextSQL.as_tool(engine)
    first = tool("所有客户")
    second = tool("只看北馆", session_id=first["session_id"])
    assert second["session_id"] == first["session_id"]
    assert "所有客户" in second["resolved_question"]


# Conversation store

def test_store_create_save_get_and_delete():
    store = MemorySessionStore()
    conversation = store.create()
    conversation.append(ConversationTurn("q", "q", sql="SELECT 1"))
    store.save(conversation)
    assert store.get(conversation.conversation_id).turns[0].sql == "SELECT 1"
    store.delete(conversation.conversation_id)
    assert store.get(conversation.conversation_id) is None


def test_store_returns_defensive_copy():
    store = MemorySessionStore()
    conversation = store.create()
    fetched = store.get(conversation.conversation_id)
    fetched.append(ConversationTurn("local", "local"))
    assert store.get(conversation.conversation_id).turns == []


def test_concurrent_session_ids_are_unique():
    store = MemorySessionStore()
    with ThreadPoolExecutor(max_workers=8) as pool:
        ids = list(pool.map(lambda _: store.create().conversation_id, range(100)))
    assert len(ids) == len(set(ids)) == 100


# Context serialization

def test_unicode_context_round_trip():
    conversation = Conversation()
    conversation.append(ConversationTurn("只看南馆", "只看南馆", "SELECT 1"))
    restored = parse_conversation_context(context_to_json(conversation))
    assert restored.to_dict() == conversation.to_dict()


def test_parser_accepts_bare_turn_list():
    restored = parse_conversation_context('[{"question":"所有客户"}]')
    assert restored.turns[0].resolved_question == "所有客户"


@pytest.mark.parametrize("value", ["not-json", "1", '{"turns": {}}'])
def test_parser_rejects_invalid_context(value):
    with pytest.raises(ValueError):
        parse_conversation_context(value)


def test_context_is_bounded_and_excludes_failed_sql():
    conversation = Conversation()
    for number in range(8):
        conversation.append(
            ConversationTurn(
                f"问题{number}", f"问题{number}", sql=f"SELECT {number}",
                error="failed" if number == 7 else None,
            )
        )
    prompt = build_contextual_question("继续", conversation)
    assert "问题0" not in prompt and "问题1" not in prompt
    assert "问题2" in prompt and "问题7" in prompt
    assert "SELECT 7" not in prompt
    assert "Current user question: 继续" in prompt
