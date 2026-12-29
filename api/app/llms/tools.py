import logging
from collections.abc import Awaitable, Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from langchain.agents.middleware import (
    AgentMiddleware,
    ModelCallLimitMiddleware,
    ModelRequest,
    ModelResponse,
    ToolCallLimitMiddleware,
    ToolErrorMiddleware,
)
from langchain_anthropic import ChatAnthropic
from langchain_anthropic.middleware import AnthropicPromptCachingMiddleware
from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool
from langgraph.prebuilt.tool_node import ToolCallRequest

from app.llms.mcp import get_mcp_tools
from app.llms.web_search import MAX_WEB_SEARCHES_PER_ANSWER, WEB_SEARCH_TOOL_NAME

logger = logging.getLogger(__name__)

# Per answer: searches beyond 4 stopped adding sources in testing, and one prod answer
# made 97 course-tool calls. Over-limit tool calls are blocked before they run and the
# model is told to answer with what it has; the model-call limit ends a run that keeps
# calling tools anyway.
SEARCH_TOOL_NAME = "search_knowledge_base"
MAX_SEARCHES_PER_ANSWER = 4
MAX_TOOL_CALLS_PER_ANSWER = 15
MAX_MODEL_CALLS_PER_ANSWER = 10

type FallbackPrompts = Callable[[], Awaitable[tuple[str, str]]]

_request_tools: ContextVar[tuple[BaseTool, ...]] = ContextVar(
    "request_tools",
    default=(),
)
_fallback_prompts: ContextVar[FallbackPrompts | None] = ContextVar(
    "fallback_prompts",
    default=None,
)
_language_reminder: ContextVar[str | None] = ContextVar(
    "language_reminder",
    default=None,
)


@contextmanager
def agent_request_tools(
    tools: Sequence[BaseTool],
    fallback: FallbackPrompts | None = None,
    language_reminder: str | None = None,
) -> Iterator[None]:
    tools_token = _request_tools.set(tuple(tools))
    fallback_token = _fallback_prompts.set(fallback)
    reminder_token = _language_reminder.set(language_reminder)
    try:
        yield
    finally:
        _language_reminder.reset(reminder_token)
        _fallback_prompts.reset(fallback_token)
        _request_tools.reset(tools_token)


async def get_agent_tools() -> list[BaseTool]:
    request_tools = _request_tools.get()
    try:
        mcp_tools = await get_mcp_tools()
    except Exception as exc:
        if not request_tools:
            raise
        logger.warning(
            "MCP tool loading failed; using request tools error_type=%s",
            type(exc).__name__,
        )
        return list(request_tools)
    return [*mcp_tools, *request_tools]


async def fallback_prompts(system_prompt: str, user_prompt: str) -> tuple[str, str]:
    """Prompts for the tool-less fallback answer: the request's own search-based
    prompts when registered, so the fallback still answers from retrieved sources."""
    build = _fallback_prompts.get()
    if build is None:
        return system_prompt, user_prompt
    try:
        return await build()
    # ruff: ignore[BLE001] -- the fallback answer must not fail on its own search
    except Exception as exc:
        logger.warning(
            "Fallback prompt search failed error_type=%s",
            type(exc).__name__,
        )
        return system_prompt, user_prompt


_LAST_CALL_NOTE = (
    "Ова е последниот чекор: не повикувај повеќе алатки. Одговори сега на "
    "прашањето со она што веќе го најде, на јазикот на корисникот."
)


def _is_claude(model: object) -> bool:
    return isinstance(model, ChatAnthropic) and "claude" in model.model


class AnswerOnLastModelCall(AgentMiddleware[Any, Any, Any]):
    """Allows no tool calls on the last model call the limit allows.

    A model that calls one tool per turn reaches the model-call limit before the
    tool-call limit, and the run then ends without an answer.
    """

    @staticmethod
    def _last_call(request: ModelRequest[Any]) -> ModelRequest[Any] | None:
        count = request.state.get("run_model_call_count", 0)
        if not isinstance(count, int) or count < MAX_MODEL_CALLS_PER_ANSWER - 1:
            return None
        messages = [*request.messages, HumanMessage(content=_LAST_CALL_NOTE)]
        # Claude rejects earlier thinking blocks once the tool list has changed, but
        # `tool_choice` may change freely.
        if _is_claude(request.model):
            return request.override(tool_choice={"type": "none"}, messages=messages)
        return request.override(tools=[], tool_choice=None, messages=messages)

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any]:
        last = self._last_call(request)
        if last is None:
            return handler(request)
        try:
            return handler(last)
        # ruff: ignore[BLE001] -- some providers reject tool history without tools
        except Exception as exc:
            logger.warning(
                "Tool-less last call failed error_type=%s", type(exc).__name__
            )
            return handler(request)

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        last = self._last_call(request)
        if last is None:
            return await handler(request)
        try:
            return await handler(last)
        # ruff: ignore[BLE001] -- some providers reject tool history without tools
        except Exception as exc:
            logger.warning(
                "Tool-less last call failed error_type=%s", type(exc).__name__
            )
            return await handler(request)


class RemindOfLanguage(AgentMiddleware[Any, Any, Any]):
    """Repeats the answer's language after the tool results, which are in Macedonian."""

    def __init__(self, reminder: str) -> None:
        super().__init__()
        self._reminder = reminder

    def _reminded(self, request: ModelRequest[Any]) -> ModelRequest[Any]:
        if not request.messages or not isinstance(request.messages[-1], ToolMessage):
            return request
        return request.override(
            messages=[*request.messages, HumanMessage(content=self._reminder)]
        )

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any]:
        return handler(self._reminded(request))

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        return await handler(self._reminded(request))


_TOOL_UNAVAILABLE = (
    "Алатката не врати одговор. Не го повторувај истото барање. Одговори со она "
    "што го знаеш од другите алатки и кажи што не можеше да провериш."
)


def _tool_unavailable(_error: Exception, _request: ToolCallRequest) -> str:
    # The stream already logs the failed call; the error text may name internal hosts.
    return _TOOL_UNAVAILABLE


def agent_middleware() -> list[AgentMiddleware[Any, Any, Any]]:
    reminder = _language_reminder.get()
    return [
        *([RemindOfLanguage(reminder)] if reminder else []),
        ToolCallLimitMiddleware(
            tool_name=SEARCH_TOOL_NAME,
            run_limit=MAX_SEARCHES_PER_ANSWER,
        ),
        # Each web search is a paid request.
        ToolCallLimitMiddleware(
            tool_name=WEB_SEARCH_TOOL_NAME,
            run_limit=MAX_WEB_SEARCHES_PER_ANSWER,
        ),
        ToolCallLimitMiddleware(run_limit=MAX_TOOL_CALLS_PER_ANSWER),
        ModelCallLimitMiddleware(
            run_limit=MAX_MODEL_CALLS_PER_ANSWER,
            exit_behavior="end",
        ),
        AnswerOnLastModelCall(),
        # Without this, one unreachable tool server ends the whole answer.
        ToolErrorMiddleware(_tool_unavailable),
    ]


def claude_agent_middleware() -> list[AgentMiddleware[Any, Any, Any]]:
    """Claude caches a prompt only on request; other providers do it on their own."""
    return [*agent_middleware(), AnthropicPromptCachingMiddleware()]


def with_cached_instructions(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Let Claude reuse the system message in the next question too.

    The middleware marks only the tools and the newest message, which differs between
    questions.
    """
    return [
        SystemMessage(
            content=[
                {
                    "type": "text",
                    "text": message.text,
                    "cache_control": {"type": "ephemeral", "ttl": "5m"},
                }
            ]
        )
        if isinstance(message, SystemMessage)
        else message
        for message in messages
    ]
