import asyncio
from collections.abc import AsyncIterator
from typing import Any

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.tools import BaseTool, tool

from app.llms import anthropic, opencode_go
from app.llms.models import Model
from app.schemas.chat_credentials import ChatCredentialSecret


@tool
def lookup(text: str) -> str:
    """Look up a fact."""
    return text


async def _tools() -> list[BaseTool]:
    return [lookup]


async def _request_kwargs(
    monkeypatch: pytest.MonkeyPatch, model: Model
) -> dict[str, Any]:
    seen: list[dict[str, Any]] = []

    async def stream(
        _self: ChatAnthropic, messages: list[BaseMessage], *_args: object, **kwargs: Any
    ) -> AsyncIterator[ChatGenerationChunk]:
        seen.append({**kwargs, "system": messages[0].content})
        yield ChatGenerationChunk(
            message=AIMessageChunk(content="ok", chunk_position="last")
        )

    monkeypatch.setattr(ChatAnthropic, "_astream", stream)
    prompts: dict[str, Any] = {
        "system_prompt": "system",
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": 100,
    }
    if model.value.startswith("opencode-go:"):
        monkeypatch.setattr(opencode_go, "get_agent_tools", _tools)
        response = await opencode_go.stream_opencode_go_agent_response(
            "question",
            model,
            credential=ChatCredentialSecret(provider="opencode-go", api_key="key"),
            conversation_id="conversation",
            **prompts,
        )
    else:
        monkeypatch.setattr(anthropic, "get_agent_tools", _tools)
        response = await anthropic.stream_anthropic_agent_response(
            "question",
            model,
            credential=ChatCredentialSecret(provider="anthropic", api_key="key"),
            **prompts,
        )
    async for _ in response.body_iterator:
        pass
    assert len(seen) == 1
    return seen[0]


@pytest.mark.parametrize(
    "model", [Model.CLAUDE_SONNET_5_6, Model.OPENCODE_GO_CLAUDE_HAIKU_5_5]
)
def test_claude_agent_caches_the_prompt_and_the_tools(
    monkeypatch: pytest.MonkeyPatch, model: Model
) -> None:
    kwargs = asyncio.run(_request_kwargs(monkeypatch, model))

    assert kwargs["cache_control"] == {"type": "ephemeral", "ttl": "5m"}
    assert kwargs["tools"][-1]["cache_control"] == {"type": "ephemeral", "ttl": "5m"}
    assert kwargs["system"] == [
        {
            "type": "text",
            "text": "system",
            "cache_control": {"type": "ephemeral", "ttl": "5m"},
        }
    ]


def test_other_go_models_get_no_claude_cache_option(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kwargs = asyncio.run(_request_kwargs(monkeypatch, Model.OPENCODE_GO_QWEN4_MAX))

    assert "cache_control" not in kwargs
    assert kwargs["system"] == "system"
