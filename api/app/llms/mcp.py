import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Sequence
from typing import Final, Protocol, assert_never

import httpx
from anyio import get_cancelled_exc_class
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.interceptors import (
    MCPToolCallRequest,
    MCPToolCallResult,
)
from langchain_mcp_adapters.sessions import (
    Connection,
    SSEConnection,
    StreamableHttpConnection,
)
from mcp.shared._httpx_utils import create_mcp_http_client

from app.utils.posthog_client import capture
from app.utils.settings import McpServerSettings, Settings
from app.utils.timing import timed

logger = logging.getLogger(__name__)

# FINKI Hub's MCP servers recognise this name when they report who calls them.
_USER_AGENT = "finki-hub-chat-bot"

# The background refresh runs this long before the list expires, so no answer waits.
_REFRESH_LEAD_SECONDS: Final = 60.0
_MIN_REFRESH_INTERVAL_SECONDS: Final = 60.0

# The client itself would wait five minutes for a server that stopped responding.
_TOOL_CALL_TIMEOUT_SECONDS: Final = 30.0
# A call that ran out of time still closes its session on the same stuck server.
_SESSION_CLOSE_TIMEOUT_SECONDS: Final = 2.0

settings = Settings()

mcp_client: MultiServerMCPClient | None = None


class NamedTool(Protocol):
    name: str


mcp_tools: list[BaseTool] | None = None
mcp_tools_fetched_at: float = 0.0


async def _limit_session_close(request: httpx.Request) -> None:
    if request.method == "DELETE":
        request.extensions["timeout"] = httpx.Timeout(
            _SESSION_CLOSE_TIMEOUT_SECONDS,
        ).as_dict()


def _mcp_http_client(
    headers: dict[str, str] | None = None,
    timeout: httpx.Timeout | None = None,
    auth: httpx.Auth | None = None,
) -> httpx.AsyncClient:
    client = create_mcp_http_client(headers=headers, timeout=timeout, auth=auth)
    client.event_hooks["request"].append(_limit_session_close)
    return client


async def _limit_call_time(
    request: MCPToolCallRequest,
    handler: Callable[[MCPToolCallRequest], Awaitable[MCPToolCallResult]],
) -> MCPToolCallResult:
    async with asyncio.timeout(_TOOL_CALL_TIMEOUT_SECONDS):
        return await handler(request)


def build_mcp_client() -> MultiServerMCPClient:
    """
    Return a singleton MultiServerMCPClient instance.
    If the client is not already created, it initializes a new one.
    The client is configured for all provided MCP servers.
    """
    global mcp_client  # ruff: ignore[PLW0603] -- this function owns the process-local client

    if mcp_client is not None:
        return mcp_client

    logger.info("Building MCP client...")

    connections: dict[str, Connection] = {}

    for server in settings.mcp_server_configs():
        logger.info(
            "Adding %s connection to MCP client: %s",
            server.transport,
            server.name,
        )
        connections[server.name] = _connection_for_server(server)

    logger.info(
        "Building MCP client with %d connections: %s",
        len(connections),
        list(connections.keys()),
    )

    mcp_client = MultiServerMCPClient(
        connections=connections,
        tool_interceptors=[_limit_call_time],
    )

    return mcp_client


def _connection_for_server(server: McpServerSettings) -> Connection:
    connection: Connection
    match server.transport:
        case "streamable_http":
            connection = StreamableHttpConnection(
                {
                    "url": server.url,
                    "transport": "streamable_http",
                    "httpx_client_factory": _mcp_http_client,
                },
            )
        case "sse":
            connection = SSEConnection(
                {"url": server.url, "transport": "sse"},
            )
        case unreachable:
            assert_never(unreachable)

    headers = {"User-Agent": _USER_AGENT}
    api_key = server.api_key.strip()
    if api_key:
        headers |= (
            {"Authorization": f"Bearer {api_key}"}
            if server.auth == "bearer"
            else {"X-Api-Key": api_key}
        )
    connection["headers"] = headers
    return connection


def _filter_tools[ToolT: NamedTool](
    tools: Sequence[ToolT],
    server: McpServerSettings,
) -> list[ToolT]:
    allowed_tools = set(server.allowed_tools)
    blocked_tools = set(server.blocked_tools)
    return [
        tool
        for tool in tools
        if (not allowed_tools or tool.name in allowed_tools)
        and tool.name not in blocked_tools
    ]


async def get_mcp_tools() -> list[BaseTool]:
    """
    Return the cached list of MCP tools, loading it only when missing or older than
    MCP_TOOLS_TTL seconds. `keep_mcp_tools_fresh` normally reloads it before then.
    """
    if (
        mcp_tools is not None
        and time.monotonic() - mcp_tools_fetched_at < settings.MCP_TOOLS_TTL
    ):
        return mcp_tools

    return await _refresh_mcp_tools()


async def keep_mcp_tools_fresh() -> None:
    """Load the tool list now and reload it shortly before it expires, until cancelled."""
    task = asyncio.current_task()
    while True:
        try:
            await _refresh_mcp_tools()
        except Exception:
            logger.exception("Background refresh of MCP tools failed")
        # Client cleanup can replace a cancellation with its own error, which the
        # refresh then treats as a failed server.
        if task is not None and task.cancelling():
            return
        expires_in = (
            0.0
            if mcp_tools is None
            else settings.MCP_TOOLS_TTL - (time.monotonic() - mcp_tools_fetched_at)
        )
        await asyncio.sleep(
            max(expires_in - _REFRESH_LEAD_SECONDS, _MIN_REFRESH_INTERVAL_SECONDS),
        )


async def _refresh_mcp_tools() -> list[BaseTool]:
    global mcp_tools, mcp_tools_fetched_at  # ruff: ignore[PLW0603] -- this function owns the process-local TTL cache

    now = time.monotonic()
    ttl = settings.MCP_TOOLS_TTL

    servers = settings.mcp_server_configs()
    if not servers:
        mcp_tools = []
        mcp_tools_fetched_at = now
        return mcp_tools

    client = build_mcp_client()
    # A no-op in the background; the span on a request flags an answer that had to wait.
    failed_server_names: list[str] = []
    successful_server_count = 0
    with timed("agent.mcp_tools"):
        fetched: list[BaseTool] = []
        for server in servers:
            server_label = server.name if server.name != server.url else "legacy_url"
            try:
                server_tools = await client.get_tools(server_name=server.name)
            except get_cancelled_exc_class():
                logger.warning(
                    "MCP server tool loading cancelled; propagating cancellation: %s",
                    server_label,
                )
                raise
            except Exception as exc:
                failed_server_names.append(server_label)
                logger.warning(
                    "MCP server tool loading failed; skipping server: %s",
                    server_label,
                    exc_info=True,
                )
                capture(
                    "server",
                    "mcp_server_tool_loading_failed",
                    {
                        "server_name": server_label,
                        "transport": server.transport,
                        "error_type": type(exc).__name__,
                    },
                )
                continue
            successful_server_count += 1
            fetched.extend(_filter_tools(server_tools, server))

    if failed_server_names:
        if successful_server_count > 0:
            logger.warning(
                "Fetched %d MCP tools from %d/%d MCP servers; failed servers (%s) "
                "will be retried in %d seconds",
                len(fetched),
                successful_server_count,
                len(servers),
                ", ".join(failed_server_names),
                settings.MCP_DEGRADED_TOOLS_TTL,
            )
            # Expire early, so every answer does not wait on a server that is down.
            mcp_tools = fetched
            mcp_tools_fetched_at = now - ttl + settings.MCP_DEGRADED_TOOLS_TTL
            return fetched

        logger.warning(
            "All MCP servers failed (%s); keeping previously cached tools (if any) "
            "and retrying on the next request instead of caching the failed refresh",
            ", ".join(failed_server_names),
        )
        return mcp_tools if mcp_tools is not None else []

    mcp_tools = fetched
    mcp_tools_fetched_at = now

    logger.info(
        "Fetched and cached %d MCP tools (TTL=%ds): %s",
        len(mcp_tools),
        ttl,
        ", ".join(tool.name for tool in mcp_tools),
    )

    return mcp_tools
