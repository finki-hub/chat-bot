import asyncio
import json

import pytest
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langchain_mcp_adapters.tools import convert_mcp_tool_to_langchain_tool
from mcp.types import Tool

from app.llms import mcp
from app.llms.agents import StreamObservation, create_agent_token_generator
from app.llms.tools import agent_middleware
from app.utils.settings import McpServerSettings, Settings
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


async def _frozen_server(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
) -> None:
    """Open a session, then accept every later request without ever answering it."""
    try:
        while head := await reader.readuntil(b"\r\n\r\n"):
            length = 0
            for line in head.lower().split(b"\r\n"):
                if line.startswith(b"content-length:"):
                    length = int(line.split(b":")[1])
            body = await reader.readexactly(length)
            if b'"initialize"' in body:
                payload = json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": json.loads(body)["id"],
                        "result": {
                            "protocolVersion": "2025-06-18",
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": "frozen", "version": "1"},
                        },
                    },
                ).encode()
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    b"Mcp-Session-Id: s1\r\nContent-Length: %d\r\n\r\n%s"
                    % (len(payload), payload),
                )
            elif b"notifications/initialized" in body:
                writer.write(b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\n\r\n")
    except asyncio.IncompleteReadError, ConnectionError:
        pass
    finally:
        writer.close()


@pytest.mark.anyio
async def test_tool_call_gives_up_on_a_server_that_froze(monkeypatch):
    monkeypatch.setattr(mcp, "_TOOL_CALL_TIMEOUT_SECONDS", 0.5)
    monkeypatch.setattr(mcp, "_SESSION_CLOSE_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(mcp, "mcp_client", None)
    server = await asyncio.start_server(_frozen_server, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    config = McpServerSettings(
        name="frozen",
        url=f"http://127.0.0.1:{port}/mcp",
        transport="streamable_http",
    )
    monkeypatch.setattr(mcp, "settings", Settings(MCP_SERVERS=[config]))
    client = mcp.build_mcp_client()
    frozen = convert_mcp_tool_to_langchain_tool(
        None,
        Tool(name="get_course", inputSchema={"type": "object", "properties": {}}),
        connection=client.connections["frozen"],
        tool_interceptors=client.tool_interceptors,
    )

    try:
        async with asyncio.timeout(5):
            with pytest.raises(TimeoutError):
                await frozen.ainvoke({})
    finally:
        server.close()
