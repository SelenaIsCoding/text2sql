# Multi-turn test suite

The multi-turn tests use mocked model responses and temporary SQLite databases.
They do not require provider credentials or a local business database.

Run the deterministic suite:

```bash
pytest tests/test_conversation.py tests/test_multiturn.py -q
```

The MCP tests are collected when the optional MCP runtime is installed:

```bash
pytest tests/test_multiturn.py -k mcp -q
```
