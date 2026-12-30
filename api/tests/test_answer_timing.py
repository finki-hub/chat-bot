import json
import logging
from collections.abc import AsyncIterator
from typing import cast
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage

from app.api import chat as chat_api
from app.llms.agents import StreamObservation, create_agent_token_generator
from app.llms.models import Model
from app.schemas.chat import ChatSchema
from app.utils.timing import RequestTimings


class _Clock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def perf_counter(self) -> float:
        return self.now


def _ended(output_tokens: int, reasoning: int = 0) -> dict[str, object]:
    message = AIMessage(
        content="",
        usage_metadata={
            "input_tokens": 1_000,
            "output_tokens": output_tokens,
            "total_tokens": 1_000 + output_tokens,
            "input_token_details": {"cache_read": 900},
            "output_token_details": {"reasoning": reasoning},
        },
    )
    return {"event": "on_chat_model_end", "data": {"output": message}}


def _text(text: str) -> dict[str, object]:
    return {
        "event": "on_chat_model_stream",
        "data": {"chunk": AIMessageChunk(content=text)},
    }


class _Agent:
    """One turn that calls a tool (1 s), the tool (0.5 s), one turn that answers (3 s)."""

    def __init__(self, clock: _Clock) -> None:
        self.clock = clock

    async def astream_events(self, *_args, **_kwargs) -> AsyncIterator[object]:
        tool = {"name": "get_course", "run_id": "run-1"}
        steps: list[tuple[float, dict[str, object]]] = [
            (0.0, {"event": "on_chat_model_start", "data": {}}),
            (1.0, _ended(20)),
            (0.0, {**tool, "event": "on_tool_start", "data": {"input": {}}}),
            (
                0.5,
                {
                    **tool,
                    "event": "on_tool_end",
                    "data": {"output": ToolMessage("ok", tool_call_id="run-1")},
                },
            ),
            (0.0, {"event": "on_chat_model_start", "data": {}}),
            (1.0, _text("Одговор")),
            (2.0, _ended(150, reasoning=50)),
        ]
        for wait, event in steps:
            self.clock.now += wait
            yield event


@pytest.mark.anyio
async def test_timing_separates_model_tools_and_first_text(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    clock = _Clock()
    monkeypatch.setattr("app.llms.agents.time.perf_counter", clock.perf_counter)
    captured: list[dict[str, object]] = []
    monkeypatch.setattr(
        chat_api,
        "capture",
        lambda _distinct_id, _event, props: captured.append(props),
    )
    observation = StreamObservation(distinct_id="user-1", response_id="response-1")
    payload = ChatSchema.model_validate(
        {
            "interface": "web",
            "inference_model": Model.GPT_6_LUNA,
            "messages": [{"role": "user", "content": "Прашање?"}],
        },
    )
    stream = chat_api._instrument_stream(  # noqa: SLF001
        create_agent_token_generator(
            cast("object", _Agent(clock)),  # type: ignore[arg-type]
            [HumanMessage("Прашање?")],
            observation,
        ),
        payload=payload,
        response_id=uuid4(),
        timings=RequestTimings(),
        distinct_id="user-1",
        session_id=None,
        observation=observation,
    )
    chunks = [str(chunk) async for chunk in stream]

    meta = json.loads(chunks[-1].split("data:", 1)[1])
    timing = meta["timing"]
    assert timing["first_event_ms"] == 1_000.0
    assert timing["ttft_ms"] == 2_500.0
    assert timing["total_ms"] == 4_500.0
    assert timing["model_ms"] == 4_000.0
    assert timing["model_turns"] == 2
    assert timing["tokens_per_sec"] == 50.0
    assert timing["tools"] == [{"name": "get_course", "ms": 500.0, "ok": True}]
    [tool_line] = [m for m in caplog.messages if m.startswith("chat.tool ")]
    assert json.loads(tool_line.removeprefix("chat.tool ")) == {
        "name": "get_course",
        "ms": 500.0,
        "ok": True,
        "test": False,
    }
    assert meta["cost"]["input_usd"] == pytest.approx(0.000038)
    assert captured[0]["llm_generation_ms"] == 4_000.0
    assert captured[0]["ttft_ms"] == 2_500.0
