"""Native agentic tool-calling loop on raw provider SDKs.

This module provides a small, dependency-free agent loop that talks directly to
provider SDKs. Two backends are selected via
the existing ``"provider:model"`` string convention:

- ``anthropic:<model>`` → the raw ``anthropic`` SDK with prompt caching.
- ``openai:<model>``    → the raw ``openai`` SDK, honoring ``OPENAI_BASE_URL`` so
  any OpenAI-compatible endpoint works (OpenRouter, Ollama, vLLM, …).

Provider SDKs are imported lazily; a missing SDK raises a clear error naming the
extra to install.

The loop returns a list of lightweight message objects (`HumanMessage`,
`AIMessage`, `ToolMessage`) whose attribute surface matches exactly what
``generate._parse_result`` reads duck-typed from these messages
(``tool_calls``, ``content``, ``type``, ``response_metadata`` with ``timestamp``
and ``usage``; plus ``name``/``tool_call_id`` on tool messages), so the rest of
the framework is unchanged.
"""

from __future__ import annotations

import inspect
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, get_type_hints

# Maximum model/tool rounds per query.
MAX_ITERATIONS = 8


def _positive_env_number(name: str, default: float) -> float:
    """Read a positive numeric setting while keeping library defaults safe."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc
    if value <= 0:
        raise ValueError(f"{name} must be greater than zero")
    return value


# ---------------------------------------------------------------------------
# Internal message representation
#
# Three separate dataclasses so that _parse_result's duck-typed detection works
# unchanged: only ToolMessage carries `name`/`tool_call_id`, only AIMessage
# carries `tool_calls`, and `type` distinguishes them.
# ---------------------------------------------------------------------------


@dataclass
class HumanMessage:
    content: str
    type: str = "human"
    response_metadata: dict = field(default_factory=dict)


@dataclass
class AIMessage:
    content: Any = ""
    tool_calls: list = field(default_factory=list)  # [{"id","name","args"}]
    type: str = "ai"
    response_metadata: dict = field(default_factory=dict)  # {"timestamp","usage"}


@dataclass
class ToolMessage:
    content: str
    name: str
    tool_call_id: str
    type: str = "tool"
    response_metadata: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Tool schema derivation from plain functions
# ---------------------------------------------------------------------------

_PY_TO_JSON = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


def _function_to_schema(func: Callable) -> dict:
    """Derive a neutral JSON tool schema from a plain function's signature + docstring.

    Returns {"name", "description", "parameters"} where parameters is a JSON
    Schema object. Provider backends adapt this to their own tool format.
    """
    sig = inspect.signature(func)
    try:
        hints = get_type_hints(func)
    except Exception:
        hints = {}

    properties: dict = {}
    required: list = []
    for name, param in sig.parameters.items():
        if name in ("self", "cls"):
            continue
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        annotation = hints.get(name, param.annotation)
        json_type = _PY_TO_JSON.get(annotation, "string")
        properties[name] = {"type": json_type}
        if param.default is inspect.Parameter.empty:
            required.append(name)

    return {
        "name": func.__name__,
        "description": (inspect.getdoc(func) or "").strip(),
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": required,
        },
    }


# ---------------------------------------------------------------------------
# Context guard (replaces deepagents' summarization middleware)
# ---------------------------------------------------------------------------

_TRUNCATED_STUB = "[Earlier tool output truncated to fit the context window.]"


def _estimate_tokens(text: str) -> int:
    return len(text) // 4


def _apply_context_guard(messages: list, token_limit: int) -> None:
    """Keep the transcript under a rough token budget.

    A simple guard: if the estimated size exceeds ``token_limit``, truncate the
    oldest tool-result contents first (keeping the two most recent messages
    intact). For very large schemas this trades some trace fidelity for staying
    under the window.
    """
    if not token_limit or token_limit <= 0:
        return

    def total() -> int:
        return sum(
            _estimate_tokens(m.content if isinstance(m.content, str) else str(m.content))
            for m in messages
        )

    if total() <= token_limit:
        return

    for msg in messages[:-2]:
        if (
            getattr(msg, "type", None) == "tool"
            and isinstance(msg.content, str)
            and msg.content != _TRUNCATED_STUB
            and len(msg.content) > len(_TRUNCATED_STUB)
        ):
            msg.content = _TRUNCATED_STUB
            if total() <= token_limit:
                return


# ---------------------------------------------------------------------------
# Provider backends
# ---------------------------------------------------------------------------


class _Backend:
    """Base backend. Subclasses convert the internal transcript to provider
    format, call the API, and return (text, tool_calls, usage)."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.request_budget: float | None = None

    def _request_client(self):
        """Bound this request by the remaining loop budget without SDK retries."""
        timeout = _positive_env_number("TEXT2SQL_REQUEST_TIMEOUT", 30.0)
        if self.request_budget is not None:
            timeout = min(timeout, self.request_budget)
        return self._client.with_options(timeout=timeout, max_retries=0)

    def generate(self, system_prompt: str, tool_schemas: list, messages: list):
        raise NotImplementedError


class _AnthropicBackend(_Backend):
    def __init__(self, model_name: str, max_tokens: int = 4096):
        super().__init__(model_name)
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - exercised via message
            raise ImportError(
                "The 'anthropic' provider requires the anthropic SDK. "
                "Install it with: pip install 'text2sql-framework[anthropic]'"
            ) from exc
        # Honor ANTHROPIC_BASE_URL if set (for gateways/proxies); otherwise default.
        self._client = anthropic.Anthropic()
        self.max_tokens = max_tokens

    def _tools_payload(self, tool_schemas: list) -> list:
        return [
            {
                "name": s["name"],
                "description": s["description"],
                "input_schema": s["parameters"],
            }
            for s in tool_schemas
        ]

    def _messages_payload(self, messages: list) -> list:
        payload: list = []
        pending_tool_results: list = []

        def _flush():
            nonlocal pending_tool_results
            if pending_tool_results:
                payload.append({"role": "user", "content": pending_tool_results})
                pending_tool_results = []

        for msg in messages:
            if msg.type == "tool":
                pending_tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": msg.tool_call_id,
                        "content": msg.content,
                    }
                )
                continue

            _flush()
            if msg.type == "human":
                payload.append({"role": "user", "content": msg.content})
            elif msg.type == "ai":
                blocks: list = []
                text = _content_to_text(msg.content)
                if text.strip():
                    blocks.append({"type": "text", "text": text})
                for tc in msg.tool_calls:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc["id"],
                            "name": tc["name"],
                            "input": tc["args"],
                        }
                    )
                if not blocks:
                    blocks.append({"type": "text", "text": "(no output)"})
                payload.append({"role": "assistant", "content": blocks})

        _flush()
        return payload

    def generate(self, system_prompt: str, tool_schemas: list, messages: list):
        system_blocks = [
            {
                "type": "text",
                "text": system_prompt,
                "cache_control": {"type": "ephemeral"},
            }
        ]
        resp = self._request_client().messages.create(
            model=self.model_name,
            max_tokens=self.max_tokens,
            system=system_blocks,
            messages=self._messages_payload(messages),
            tools=self._tools_payload(tool_schemas),
        )

        text_parts: list = []
        tool_calls: list = []
        for block in resp.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append(
                    {"id": block.id, "name": block.name, "args": dict(block.input)}
                )

        usage = {
            "input_tokens": getattr(resp.usage, "input_tokens", 0) or 0,
            "output_tokens": getattr(resp.usage, "output_tokens", 0) or 0,
        }
        return "".join(text_parts), tool_calls, usage


class _OpenAIBackend(_Backend):
    def __init__(self, model_name: str):
        super().__init__(model_name)
        try:
            import openai
        except ImportError as exc:  # pragma: no cover - exercised via message
            raise ImportError(
                "The 'openai' provider requires the openai SDK. "
                "Install it with: pip install 'text2sql-framework[openai]'"
            ) from exc
        # Honor OPENAI_BASE_URL so OpenRouter / Ollama / vLLM / any OpenAI-compatible
        # endpoint works. The SDK also reads this env var itself, but we pass it
        # explicitly for clarity.
        base_url = os.environ.get("OPENAI_BASE_URL")
        self._base_url = base_url or ""
        timeout = _positive_env_number("TEXT2SQL_REQUEST_TIMEOUT", 30.0)
        client_options = {"timeout": timeout, "max_retries": 0}
        self._client = (
            openai.OpenAI(base_url=base_url, **client_options)
            if base_url
            else openai.OpenAI(**client_options)
        )

    def _tools_payload(self, tool_schemas: list) -> list:
        return [
            {
                "type": "function",
                "function": {
                    "name": s["name"],
                    "description": s["description"],
                    "parameters": s["parameters"],
                },
            }
            for s in tool_schemas
        ]

    def _messages_payload(self, system_prompt: str, messages: list) -> list:
        payload: list = [{"role": "system", "content": system_prompt}]
        for msg in messages:
            if msg.type == "human":
                payload.append({"role": "user", "content": msg.content})
            elif msg.type == "ai":
                text = _content_to_text(msg.content)
                entry: dict = {"role": "assistant", "content": text or None}
                if msg.tool_calls:
                    entry["tool_calls"] = [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": json.dumps(tc["args"]),
                            },
                        }
                        for tc in msg.tool_calls
                    ]
                payload.append(entry)
            elif msg.type == "tool":
                payload.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.tool_call_id,
                        "content": msg.content,
                    }
                )
        return payload

    def generate(self, system_prompt: str, tool_schemas: list, messages: list):
        tools_payload = self._tools_payload(tool_schemas)
        request_options: dict[str, Any] = {}
        # SiliconFlow's Qwen3 models may default to extended thinking. That is
        # useful for hard one-shot prompts but can make each tool-loop round take
        # longer than the request timeout. Agentic SQL already reasons through
        # tool calls, so use the faster non-thinking mode unless explicitly opted in.
        if "siliconflow" in self._base_url.lower() and "qwen3" in self.model_name.lower():
            enable_thinking = os.environ.get(
                "TEXT2SQL_ENABLE_THINKING", "false"
            ).lower() in {"1", "true", "yes", "on"}
            request_options["extra_body"] = {"enable_thinking": enable_thinking}

        resp = self._request_client().chat.completions.create(
            model=self.model_name,
            messages=self._messages_payload(system_prompt, messages),
            tools=tools_payload or None,
            **request_options,
        )
        choice = resp.choices[0]
        message = choice.message
        text = message.content or ""

        tool_calls: list = []
        for tc in getattr(message, "tool_calls", None) or []:
            raw_args = getattr(tc.function, "arguments", "") or ""
            try:
                args = json.loads(raw_args) if raw_args else {}
            except (json.JSONDecodeError, TypeError):
                args = {}
            tool_calls.append({"id": tc.id, "name": tc.function.name, "args": args})

        usage = {}
        if getattr(resp, "usage", None):
            usage = {
                "input_tokens": getattr(resp.usage, "prompt_tokens", 0) or 0,
                "output_tokens": getattr(resp.usage, "completion_tokens", 0) or 0,
            }
        return text, tool_calls, usage


def _content_to_text(content: Any) -> str:
    """Coerce a message content (str or list of text blocks) to a plain string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"
        )
    return str(content)


def _get_backend(model_str: str) -> _Backend:
    """Parse 'provider:model_name' and return the matching native backend."""
    if ":" in model_str:
        provider, model_name = model_str.split(":", 1)
    else:
        provider, model_name = "anthropic", model_str

    provider = provider.lower()
    if provider == "anthropic":
        return _AnthropicBackend(model_name)
    if provider == "openai":
        return _OpenAIBackend(model_name)
    raise ValueError(
        f"Unsupported provider: {provider!r}. "
        "Native backends are 'anthropic' and 'openai'. For OpenAI-compatible "
        "endpoints (OpenRouter, Ollama, vLLM, ...), use 'openai:<model>' and set "
        "OPENAI_BASE_URL."
    )


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


class NativeAgent:
    """A native tool-calling agent over the text2sql tools and system prompt.

    Mirrors the old DeepAgent interface: ``invoke({"messages": [...]})`` returns
    ``{"messages": [<message objects>]}``.
    """

    def __init__(
        self,
        model_str: str,
        tools: list,
        system_prompt: str,
        token_limit: int = 75_000,
        stop_after_successful_execute: bool = False,
    ):
        self.backend = _get_backend(model_str)
        self.tools = list(tools)
        self._tool_map = {t.__name__: t for t in self.tools}
        self._tool_schemas = [
            _function_to_schema(t) for t in self.tools
            if not getattr(t, "_hidden_from_model", False)
        ]
        self.system_prompt = system_prompt
        self.token_limit = token_limit
        self.stop_after_successful_execute = stop_after_successful_execute

    def _execute_tool(self, name: str, args: dict) -> str:
        func = self._tool_map.get(name)
        if func is None:
            return f"Unknown tool: {name}"
        try:
            return func(**(args or {}))
        except Exception as exc:  # surface tool errors to the model, don't crash
            return f"Tool error: {exc}"

    def invoke(self, input_dict: dict) -> dict:
        on_step = input_dict.get("on_step")
        is_complete = input_dict.get("is_complete")
        validate_final = input_dict.get("validate_final")
        on_round_limit = input_dict.get("on_round_limit")
        messages: list = []
        for msg in input_dict.get("messages", []):
            if msg.get("role") == "user":
                messages.append(HumanMessage(content=msg["content"]))
        if not messages:
            messages.append(HumanMessage(content=""))

        max_iterations = int(
            _positive_env_number("TEXT2SQL_MAX_ITERATIONS", MAX_ITERATIONS)
        )
        successful_calls: dict[str, str] = {}
        previous_calls: set[str] = set()
        stalled_rounds = 0
        deadline = time.monotonic() + _positive_env_number("TEXT2SQL_QUERY_TIMEOUT", 120.0)
        stop_reason = "iteration_limit"
        model_round = 0
        tool_round = 0
        for _ in range(max_iterations):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                stop_reason = "query_timeout"
                break
            if isinstance(self.backend, _Backend):
                self.backend.request_budget = remaining
            _apply_context_guard(messages, self.token_limit)
            if on_step:
                on_step("model.request_started", {"round": model_round + 1})
            text, tool_calls, usage = self.backend.generate(
                self.system_prompt, self._tool_schemas, messages
            )
            messages.append(
                AIMessage(
                    content=text,
                    tool_calls=tool_calls,
                    response_metadata={"timestamp": time.time(), "usage": usage},
                )
            )
            model_round += 1
            if on_step:
                on_step(
                    f"model.round_{model_round}",
                    {"content": text, "tool_calls": tool_calls, "metadata": {"usage": usage}},
                )
            if not tool_calls:
                feedback = validate_final() if validate_final else None
                if feedback:
                    messages.append(HumanMessage(content=feedback))
                    if on_step:
                        on_step("final.rejected", {"reason": feedback})
                    continue
                stop_reason = "final_response"
                break
            stop_after_tools = False
            current_calls: set[str] = set()
            for tc in tool_calls:
                if time.monotonic() >= deadline:
                    stop_reason = "query_timeout"
                    stop_after_tools = True
                    break
                signature = json.dumps(
                    [tc["name"], tc.get("args", {})],
                    ensure_ascii=False,
                    sort_keys=True,
                    default=str,
                )
                current_calls.add(signature)
                if signature in successful_calls:
                    output = successful_calls[signature]
                    stop_after_tools = self.stop_after_successful_execute
                    duplicate = True
                    execution_ms = 0.0
                else:
                    duplicate = False
                    tool_started = time.time()
                    output = self._execute_tool(tc["name"], tc.get("args", {}))
                    execution_ms = round((time.time() - tool_started) * 1000, 1)
                    failed = output.startswith(("SQL Error:", "Tool error:", "Blocked:"))
                    if failed and tc["name"] == "execute_sql":
                        output += (
                            "\nRetry requirement: correct only the SQL error while preserving "
                            "every filter, grouping dimension, requested category, and business "
                            "constraint from the original question. Execute one complete SQL "
                            "statement; do not reduce the requested scope to make it succeed."
                        )
                    if not failed:
                        # Planning reads and updates workflow state. A previous
                        # answer can be stale after inspection establishes evidence.
                        if tc["name"] != "plan_query":
                            successful_calls[signature] = output
                        if self.stop_after_successful_execute and tc["name"] == "execute_sql":
                            stop_after_tools = True
                messages.append(
                    ToolMessage(
                        content=output,
                        name=tc["name"],
                        tool_call_id=tc["id"],
                        response_metadata={
                            "timestamp": time.time(),
                            "execution_ms": execution_ms,
                            "duplicate": duplicate,
                        },
                    )
                )
                tool_round += 1
                if on_step:
                    on_step(
                        f"tool.round_{tool_round}",
                        {
                            "name": tc["name"],
                            "tool_call_id": tc["id"],
                            "content": output,
                            "metadata": {
                                "execution_ms": execution_ms,
                                "duplicate": duplicate,
                            },
                        },
                    )
                if is_complete and is_complete():
                    stop_reason = "final_submission"
                    stop_after_tools = True
                    break
            if stop_after_tools:
                if stop_reason not in {"query_timeout", "final_submission"}:
                    stop_reason = "successful_execute"
                break
            if current_calls and current_calls <= previous_calls:
                stalled_rounds += 1
            else:
                stalled_rounds = 0
            previous_calls = current_calls
            if stalled_rounds == 2:
                messages.append(HumanMessage(content=(
                    "Repeated tool calls made no progress. Use the existing observations "
                    "to correct the query and submit execute_sql with purpose='final'. "
                    "Do not repeat the same exploration or blocked SQL."
                )))
                if on_step:
                    on_step("tools.repeated", {"reason": "No progress; continue within the round budget."})

        if stop_reason == "iteration_limit":
            if time.monotonic() >= deadline:
                stop_reason = "query_timeout"
            else:
                recovery = on_round_limit() if on_round_limit else None
                if recovery and is_complete and is_complete():
                    messages.append(HumanMessage(content=recovery))
                    if on_step:
                        on_step("final.fallback", {"content": recovery})
                    stop_reason = "final_submission"

        return {
            "messages": messages, "steps_emitted": bool(on_step),
            "stop_reason": stop_reason,
        }


def create_deep_agent(
    model: str,
    tools: list,
    system_prompt: str,
    token_limit: int = 75_000,
    stop_after_successful_execute: bool = False,
) -> NativeAgent:
    """Create the native agent; ``token_limit`` drives the context guard."""
    return NativeAgent(
        model_str=model,
        tools=tools,
        system_prompt=system_prompt,
        token_limit=token_limit,
        stop_after_successful_execute=stop_after_successful_execute,
    )
