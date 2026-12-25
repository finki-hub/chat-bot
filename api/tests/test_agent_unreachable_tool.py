import asyncio

import pytest
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool

from app.llms import mcp
from app.llms.agents import StreamObservation, create_agent_token_generator
from app.llms.tools import agent_middleware
from tests.test_agent_recursion_limit import _events, _ToolCallingModel


@tool
async def get_course(name: str) -> str:
    """Look a course up."""
    raise ConnectionError(f"http://courses-mcp:8808 refused {name}")


@pytest.mark.anyio
async def test_unreachable_tool_server_does_not_end_the_answer():
    turns = iter(
        [
            AIMessage(
                content="",
                tool_calls=[{"name": "get_course", "args": {"name": "q"}, "id": "c1"}],
            ),
            AIMessage(content="Не можев да го проверам предметот."),
        ],
    )
    agent = create_agent(
        _ToolCallingModel(messages=turns),
        [get_course],
        middleware=agent_middleware(),
    )
    observation = StreamObservation(distinct_id="user-1", response_id="response-1")

    chunks = [
        chunk
        async for chunk in create_agent_token_generator(
            agent,
            [HumanMessage(content="Кој предмет?")],
            observation,
        )
    ]
    events = _events(chunks)

    assert not [data for name, data in events if name == "error"]
    assert [data["ok"] for name, data in events if name == "tool_result"] == [False]
    assert "Не можев" in "".join(
        data["text"] for name, data in events if name == "token"
    )
    assert [run.ok for run in observation.tool_runs] == [False]
    assert "courses-mcp" not in "".join(chunks)


@pytest.mark.anyio
async def test_tool_call_gives_up_on_a_server_that_stopped_responding(monkeypatch):
    monkeypatch.setattr(mcp, "_TOOL_CALL_TIMEOUT_SECONDS", 0.01)

    async def never_answers(_request: object) -> None:
        await asyncio.Event().wait()

    with pytest.raises(TimeoutError):
        await mcp._limit_call_time(None, never_answers)  # type: ignore[arg-type]  # noqa: SLF001
