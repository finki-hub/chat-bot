from dataclasses import dataclass

import pytest
from anyio import lowlevel

from app.llms import mcp
from app.utils.settings import McpServerSettings, Settings


@dataclass(frozen=True, slots=True)
class ToolStub:
    name: str


def server(name: str) -> McpServerSettings:
    return McpServerSettings(
        name=name,
        url=f"https://{name}-mcp:8808/mcp",
        transport="streamable_http",
    )


@pytest.mark.anyio
async def test_get_mcp_tools_keeps_partial_refresh_briefly_then_retries(
    monkeypatch,
):
    class FakeClient:
        def __init__(self) -> None:
            self.calls = {"search": 0, "records": 0}

        async def get_tools(self, *, server_name: str | None = None):
            await lowlevel.checkpoint()
            if server_name is None:
                raise AssertionError("server_name is required")
            self.calls[server_name] += 1
            if server_name == "records" and self.calls[server_name] == 1:
                raise OSError("records MCP is temporarily unavailable")
            tool_name = "web_search" if server_name == "search" else "lookup"
            return [ToolStub(tool_name)]

    fake_client = FakeClient()
    monkeypatch.setattr(mcp, "build_mcp_client", lambda: fake_client)
    monkeypatch.setattr(mcp, "capture", lambda *args: None)
    monkeypatch.setattr(
        mcp,
        "settings",
        Settings(MCP_SERVERS=[server("search"), server("records")]),
    )
    monkeypatch.setattr(mcp, "mcp_tools", None)
    monkeypatch.setattr(mcp, "mcp_tools_fetched_at", -10_000.0)
    clock = [100_000.0]
    monkeypatch.setattr("app.llms.mcp.time.monotonic", lambda: clock[0])

    degraded_tools = await mcp.get_mcp_tools()
    clock[0] += 60
    cached_tools = await mcp.get_mcp_tools()
    clock[0] += 300
    refreshed_tools = await mcp.get_mcp_tools()

    assert [tool.name for tool in degraded_tools] == ["web_search"]
    assert [tool.name for tool in cached_tools] == ["web_search"]
    assert [tool.name for tool in refreshed_tools] == ["web_search", "lookup"]
    assert fake_client.calls == {"search": 2, "records": 2}


@pytest.mark.anyio
async def test_get_mcp_tools_excludes_stale_tools_when_healthy_server_is_empty(
    monkeypatch,
):
    class FakeClient:
        async def get_tools(self, *, server_name: str | None = None):
            await lowlevel.checkpoint()
            if server_name == "broken":
                raise OSError("broken MCP is unavailable")
            return []

    def build_fake_client() -> FakeClient:
        return FakeClient()

    stale_tools = [ToolStub("stale_broken_tool")]
    monkeypatch.setattr(mcp, "build_mcp_client", build_fake_client)
    monkeypatch.setattr(mcp, "capture", lambda *args: None)
    monkeypatch.setattr(
        mcp,
        "settings",
        Settings(MCP_SERVERS=[server("broken"), server("empty")]),
    )
    monkeypatch.setattr(mcp, "mcp_tools", stale_tools)
    monkeypatch.setattr(mcp, "mcp_tools_fetched_at", -10_000.0)

    tools = await mcp.get_mcp_tools()

    assert tools == []
    assert mcp.mcp_tools == []
    assert mcp.mcp_tools_fetched_at != -10_000.0


@pytest.mark.anyio
async def test_get_mcp_tools_caches_successful_empty_response(monkeypatch):
    class FakeClient:
        async def get_tools(self, *, server_name: str | None = None):
            await lowlevel.checkpoint()
            return []

    def build_fake_client() -> FakeClient:
        return FakeClient()

    stale_tools = [ToolStub("stale_tool")]
    monkeypatch.setattr(mcp, "build_mcp_client", build_fake_client)
    monkeypatch.setattr(
        mcp,
        "settings",
        Settings(MCP_SERVERS=[server("empty")]),
    )
    monkeypatch.setattr(mcp, "mcp_tools", stale_tools)
    monkeypatch.setattr(mcp, "mcp_tools_fetched_at", -10_000.0)

    tools = await mcp.get_mcp_tools()

    assert tools == []
    assert mcp.mcp_tools == []
    assert mcp.mcp_tools_fetched_at > 0


@pytest.mark.anyio
async def test_mcp_failure_event_redacts_legacy_url_server_name(monkeypatch, caplog):
    class FakeClient:
        async def get_tools(self, *, server_name: str | None = None):
            await lowlevel.checkpoint()
            raise OSError("legacy MCP is unavailable")

    def build_fake_client() -> FakeClient:
        return FakeClient()

    legacy_url = "https://internal.example/mcp?tenant=private"
    captured_events = []
    monkeypatch.setattr(mcp, "build_mcp_client", build_fake_client)
    monkeypatch.setattr(
        mcp,
        "capture",
        lambda distinct_id, event, props: captured_events.append(
            (distinct_id, event, props),
        ),
    )
    monkeypatch.setattr(
        mcp,
        "settings",
        Settings(
            MCP_SERVERS=[],
            MCP_HTTP_URLS=legacy_url,
            MCP_API_KEY="shared-key",
        ),
    )
    monkeypatch.setattr(mcp, "mcp_tools", None)
    monkeypatch.setattr(mcp, "mcp_tools_fetched_at", -10_000.0)

    tools = await mcp.get_mcp_tools()

    assert tools == []
    assert captured_events == [
        (
            "server",
            "mcp_server_tool_loading_failed",
            {
                "server_name": "legacy_url",
                "transport": "streamable_http",
                "error_type": "OSError",
            },
        ),
    ]
    assert legacy_url not in str(captured_events)
    assert legacy_url not in caplog.text
    assert "legacy_url" in caplog.text
