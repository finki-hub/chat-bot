import asyncio
from dataclasses import dataclass

import pytest

from app import main
from app.llms import mcp
from app.utils.settings import McpServerSettings, Settings

SERVER = McpServerSettings(
    name="courses",
    url="https://courses-mcp:8808/mcp",
    transport="streamable_http",
)


@dataclass(frozen=True, slots=True)
class ToolStub:
    name: str


class StopRefreshError(Exception):
    pass


class FakeClient:
    def __init__(self, *, down: bool = False) -> None:
        self.calls = 0
        self.down = down

    async def get_tools(self, *, server_name: str | None = None) -> list[ToolStub]:
        self.calls += 1
        if self.down:
            raise OSError(f"{server_name} is down")
        return [ToolStub(f"tool_{self.calls}")]


def _use_client(monkeypatch: pytest.MonkeyPatch, client: FakeClient) -> list[float]:
    clock = [100_000.0]
    monkeypatch.setattr(mcp, "build_mcp_client", lambda: client)
    monkeypatch.setattr(mcp, "capture", lambda *_args: None)
    monkeypatch.setattr(mcp, "settings", Settings(MCP_SERVERS=[SERVER]))
    monkeypatch.setattr(mcp, "mcp_tools", None)
    monkeypatch.setattr(mcp, "mcp_tools_fetched_at", 0.0)
    monkeypatch.setattr("app.llms.mcp.time.monotonic", lambda: clock[0])
    return clock


def _sleep_through(
    monkeypatch: pytest.MonkeyPatch,
    clock: list[float],
    rounds: int,
) -> list[float]:
    slept: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)
        if len(slept) == rounds:
            raise StopRefreshError
        clock[0] += seconds

    monkeypatch.setattr("app.llms.mcp.asyncio.sleep", fake_sleep)
    return slept


@pytest.mark.anyio
async def test_background_refresh_reloads_before_the_list_expires(monkeypatch):
    client = FakeClient()
    clock = _use_client(monkeypatch, client)
    slept = _sleep_through(monkeypatch, clock, rounds=2)

    with pytest.raises(StopRefreshError):
        await mcp.keep_mcp_tools_fresh()
    tools = await mcp.get_mcp_tools()

    assert slept == [3540.0, 3540.0]
    assert [tool.name for tool in tools] == ["tool_2"]
    assert client.calls == 2


@pytest.mark.anyio
async def test_background_refresh_keeps_trying_while_servers_are_down(monkeypatch):
    client = FakeClient(down=True)
    clock = _use_client(monkeypatch, client)
    clock[0] = 5.0  # a host that has just booted
    slept = _sleep_through(monkeypatch, clock, rounds=3)

    with pytest.raises(StopRefreshError):
        await mcp.keep_mcp_tools_fresh()

    assert slept == [60.0, 60.0, 60.0]
    assert client.calls == 3


@pytest.mark.anyio
async def test_app_runs_the_refresh_only_while_it_is_up(monkeypatch):
    events: list[str] = []

    async def fake_refresh() -> None:
        events.append("started")
        try:
            await asyncio.Event().wait()
        finally:
            events.append("stopped")

    monkeypatch.setattr(main, "keep_mcp_tools_fresh", fake_refresh)

    async with main._background_mcp_refresh(  # noqa: SLF001
        Settings(MCP_SERVERS=[SERVER])
    ):
        await asyncio.sleep(0)
        assert events == ["started"]

    assert events == ["started", "stopped"]


@pytest.mark.anyio
async def test_refresh_stops_when_cancelling_a_load_raises_another_error(monkeypatch):
    loading = asyncio.Event()

    class CleanupFailsClient:
        async def get_tools(self, *, server_name: str | None = None) -> list[ToolStub]:
            loading.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError as exc:
                raise RuntimeError(f"{server_name} cleanup failed") from exc
            return []

    # The clock stays real: a frozen one would also stop the timeout below.
    monkeypatch.setattr(mcp, "build_mcp_client", CleanupFailsClient)
    monkeypatch.setattr(mcp, "capture", lambda *_args: None)
    monkeypatch.setattr(mcp, "settings", Settings(MCP_SERVERS=[SERVER]))
    monkeypatch.setattr(mcp, "mcp_tools", None)
    task = asyncio.create_task(mcp.keep_mcp_tools_fresh())
    await loading.wait()
    task.cancel()

    done, _ = await asyncio.wait([task], timeout=1)

    assert done == {task}
