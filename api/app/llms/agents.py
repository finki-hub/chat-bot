import asyncio
import json
import logging
import time
from collections.abc import AsyncGenerator, Generator
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime
from typing import assert_never, cast

import anyio
from fastapi.responses import StreamingResponse
from langchain.agents.middleware.types import (
    AgentState,
    InputAgentState,
    OutputAgentState,
)
from langchain_core.messages import AIMessageChunk, BaseMessage
from langgraph.graph.state import CompiledStateGraph

from app.llms.email_guard import EmailGuard
from app.llms.retrieval_result import RetrievalSourcePayload
from app.llms.site_status import SERVICE_STATUS_TOOL, down_sites_note
from app.llms.web_search import WEB_SEARCH_TOOL_NAME
from app.llms.widgets import build_widgets, with_english_names
from app.schemas.sponsored_access import SafeErrorDetails, SponsoredErrorCode
from app.utils.async_iterators import closing_stream
from app.utils.posthog_client import capture
from app.utils.settings import Settings

logger = logging.getLogger(__name__)
settings = Settings()

_SENTINEL = object()

_STATUS_LABEL = "🔍 Пребарувам…"
_NO_ANSWER_MSG = "Не успеав да составам одговор. Обидете се повторно."
_INTERRUPTED_MSG = "Одговорот не може да се доврши поради грешка."
_ERROR_MSG = "Се случи грешка при обработката на барањето. Обидете се повторно."
SPONSORED_UNAVAILABLE_MSG = "Бесплатниот пристап моментално не е достапен."
# The provider refuses the sponsored key: its plan or rate limit is used up.
_PROVIDER_LIMIT_STATUS_CODES = frozenset({402, 429})
_BROAD_LOOKUP_WIDGETS = frozenset(
    {"announcements", "course", "examSessions", "exams", "payments"},
)


def _sse(event: str, payload: dict[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def token_event(text: str) -> str:
    return _sse("token", {"text": text})


def thinking_event(text: str) -> str:
    return _sse("thinking", {"text": text})


def status_event(*, stage: str, tool: str | None = None) -> str:
    payload: dict[str, object] = {
        "state": "tool_call",
        "stage": stage,
        "label": _STATUS_LABEL,
    }
    if tool:
        payload["tool"] = tool
    return _sse("status", payload)


def tool_call_event(
    *,
    call_id: str,
    name: str,
    label: str,
    tool_input: object,
) -> str:
    return _sse(
        "tool_call",
        {"id": call_id, "name": name, "label": label, "input": tool_input},
    )


def tool_result_event(
    *,
    call_id: str,
    name: str,
    ok: bool,
    summary: str,
    output: str | None = None,
) -> str:
    payload: dict[str, object] = {
        "id": call_id,
        "name": name,
        "ok": ok,
        "summary": summary,
    }
    if output is not None:
        payload["output"] = output
    return _sse("tool_result", payload)


def error_event(code: str, message: str, **details: str) -> str:
    return _sse("error", {"code": code, "message": message, **details})


def sponsored_error_event(
    code: SponsoredErrorCode,
    message: str,
    *,
    resets_at: datetime | None = None,
) -> str:
    """Emit a sponsored error while exposing only its approved reset metadata."""
    match code:
        case "free_quota_exhausted":
            reset = SafeErrorDetails(resets_at=resets_at).sse_reset()
            if reset is None:
                return error_event(code, message)
            return error_event(code, message, resets_at=reset)
        case "free_tier_unavailable" | "sponsored_request_in_progress":
            return error_event(code, message)
        case unreachable:
            assert_never(unreachable)


def meta_event(payload: dict[str, object]) -> str:
    return _sse("meta", payload)


def sources_event(sources: list[RetrievalSourcePayload]) -> str:
    return _sse("sources", {"sources": sources})


def widget_event(call_id: str, widget: dict[str, object]) -> str:
    return _sse("widget", {"id": call_id, "widget": widget})


RESET_EVENT = _sse("reset", {})
DONE_EVENT = _sse("done", {})


@dataclass(frozen=True, slots=True)
class SearchAttempt:
    # None when the search ran on the user's question itself (tool-less fallback).
    query: str | None
    hit: bool
    weak: bool
    top_score: float | None = None


@dataclass(frozen=True, slots=True)
class ToolRun:
    name: str
    ms: float
    ok: bool


# Shorter windows come from providers that send the answer in one piece.
_MIN_WRITING_MS = 200.0


@dataclass
class ModelTiming:
    """Time the model spent across the turns of one answer, tools excluded."""

    turns: int = 0
    total_ms: float = 0.0
    # Writing speed of the last turn, from its first text to its end.
    tokens_per_sec: float | None = None
    _started: float | None = None
    _first_text: float | None = None

    def start(self) -> None:
        self._started = time.perf_counter()
        self._first_text = None

    def text(self) -> None:
        if self._first_text is None:
            self._first_text = time.perf_counter()

    def end(self, output: object) -> None:
        if self._started is None:
            return
        now = time.perf_counter()
        self.turns += 1
        self.total_ms += (now - self._started) * 1000.0
        self._started = None
        self.tokens_per_sec = None
        if self._first_text is None:
            return
        writing_ms = (now - self._first_text) * 1000.0
        metadata = getattr(output, "usage_metadata", None) or {}
        details = metadata.get("output_token_details") or {}
        written = (metadata.get("output_tokens") or 0) - (details.get("reasoning") or 0)
        if written > 0 and writing_ms >= _MIN_WRITING_MS:
            self.tokens_per_sec = written / (writing_ms / 1000.0)


@dataclass
class StreamObservation:
    distinct_id: str
    response_id: str
    model: str = ""
    provider: str = ""
    usage: dict[str, int] = field(
        default_factory=lambda: {
            "input": 0,
            "output": 0,
            "total": 0,
            "cache_read": 0,
            "cache_write": 0,
            "reasoning": 0,
        },
    )
    answer_chars: int = 0
    tool_call_count: int = 0
    tool_names: set[str] = field(default_factory=set)
    tool_runs: list[ToolRun] = field(default_factory=list)
    model_timing: ModelTiming = field(default_factory=ModelTiming)
    finish_reason: str = ""
    context_chars: int = 0
    search_hit: bool = False
    searches: list[SearchAttempt] = field(default_factory=list)
    # A lookup returned a room, person, timetable or semester card.
    tool_answered: bool = False
    sources: list[RetrievalSourcePayload] = field(default_factory=list)
    # The provider's HTTP status when the generation failed with one.
    error_status_code: int | None = None
    # The answer runs on the sponsored (free) model's key.
    sponsored: bool = False


def _error_status_code(exc: BaseException) -> int | None:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    response = getattr(exc, "response", None)
    code = getattr(response, "status_code", None)
    return code if isinstance(code, int) else None


def _content_len(value: object) -> int:
    if value is None:
        return 0
    if isinstance(value, str):
        return len(value)
    content = getattr(value, "content", None)
    if isinstance(content, str):
        return len(content)
    return len(str(value))


_MAX_STREAMED_TOOL_OUTPUT = 50_000


def _tool_text(output: object) -> str:
    content = getattr(output, "content", output)
    if isinstance(content, list):
        content = "\n".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    return "" if content is None else str(content)


def _tool_output_text(output: object) -> str:
    return _tool_text(output)[:_MAX_STREAMED_TOOL_OUTPUT]


def _tool_succeeded(output: object) -> bool:
    return getattr(output, "status", None) != "error"


_TOOL_FAILED_SUMMARY = "Алатката не врати резултат"


def _tool_error_type(error: object, output: object) -> str:
    if error is not None:
        return type(error).__name__
    return "error_result" if not _tool_succeeded(output) else "failed_artifact"


# Readable labels for the MCP and request tools, matched by name fragment in order;
# the first match wins, so specific fragments come before general ones.
_TOOL_LABELS: tuple[tuple[str, str], ...] = (
    ("query_data", "Пребарувам низ податоците на ФИНКИ"),
    ("recommend_diploma_committee", "Предлагам комисија за дипломска"),
    ("exam_session", "Ги проверувам распоредите за испитни сесии"),
    ("list_exams", "Го проверувам распоредот на испити"),
    ("timetable", "Го проверувам распоредот на часови"),
    ("schedule", "Го проверувам распоредот на часови"),
    ("consultation", "Ги проверувам консултациите"),
    ("study_program", "Ги проверувам студиските програми"),
    ("course", "Ги проверувам предметите"),
    ("staff", "Ги проверувам податоците за вработените"),
    ("leadership", "Ги проверувам управата и телата на факултетот"),
    ("publication", "Ги пребарувам научните трудови"),
    ("theses", "Ги проверувам дипломските и магистерските работи"),
    ("stats", "Ги проверувам бројките"),
    ("room", "Ги проверувам просториите"),
    ("diploma", "Ги проверувам дипломските работи"),
    ("master", "Ги проверувам магистерските работи"),
    ("partner", "Ги проверувам партнерските компании"),
    ("internship", "Ги пребарувам огласите за пракса"),
    ("payment", "Ги проверувам уплатите"),
    ("service_status", "Проверувам дали работат сервисите"),
    ("quote", "Барам цитат"),
)
_FALLBACK_TOOL_LABEL = "Проверувам податоци"
_SUBJECT_LIMIT = 80
_ANNOUNCEMENTS_LABEL = "Ги проверувам огласите"
_WEB_SEARCH_LABEL = "Пребарувам на веб"


def _tool_label(name: str, tool_input: object) -> str:
    query = tool_input.get("query") if isinstance(tool_input, dict) else None
    query = query.strip() if isinstance(query, str) else ""
    # Announcement searches also take a query; keep them distinct from the
    # knowledge-base search in the step list.
    if "announcement" in name:
        return f"{_ANNOUNCEMENTS_LABEL}: {query}" if query else _ANNOUNCEMENTS_LABEL
    if name == WEB_SEARCH_TOOL_NAME:
        return f"{_WEB_SEARCH_LABEL}: {query}" if query else _WEB_SEARCH_LABEL
    label = next(
        (label for fragment, label in _TOOL_LABELS if fragment in name),
        None,
    )
    if label is None:
        return f"Пребарувам: {query}" if query else _FALLBACK_TOOL_LABEL
    # The person, course, room or search being looked up, so the step says which.
    subject = tool_input.get("name") if isinstance(tool_input, dict) else None
    subject = " ".join(subject.split()) if isinstance(subject, str) else ""
    subject = subject or " ".join(query.split())
    if len(subject) > _SUBJECT_LIMIT:
        subject = subject[: _SUBJECT_LIMIT - 1].rstrip() + "…"
    return f"{label}: {subject}" if subject else label


def _float_or_none(value: object) -> float | None:
    return float(value) if isinstance(value, int | float) else None


def _tool_artifact(output: object) -> dict[str, object]:
    artifact = getattr(output, "artifact", None)
    return artifact if isinstance(artifact, dict) else {}


# Each search returns up to 10 ranked sources; interleaving keeps every search's best
# hits visible instead of letting the first search fill the list.
_MAX_STREAM_SOURCES = 12


def _interleave_sources(
    per_search: list[list[RetrievalSourcePayload]],
) -> list[RetrievalSourcePayload]:
    merged: list[RetrievalSourcePayload] = []
    seen: set[tuple[object, object]] = set()
    for rank in range(max((len(found) for found in per_search), default=0)):
        for found in per_search:
            if rank >= len(found):
                continue
            source = found[rank]
            key = (source["kind"], source["id"])
            if key not in seen:
                seen.add(key)
                merged.append(source)
    return merged[:_MAX_STREAM_SOURCES]


def _search_sources(artifact: dict[str, object]) -> list[RetrievalSourcePayload]:
    found = artifact.get("sources")
    if not isinstance(found, list):
        return []
    return [
        cast("RetrievalSourcePayload", source)
        for source in found
        if isinstance(source, dict) and "kind" in source and "id" in source
    ]


def capture_tool_called(
    observation: StreamObservation | None,
    *,
    tool: str,
    latency_ms: float,
    success: bool,
    arg_len: int,
    result_len: int,
    search: dict[str, object] | None = None,
) -> None:
    if observation is None:
        return
    capture(
        observation.distinct_id,
        "tool_called",
        {
            "response_id": observation.response_id,
            "model": observation.model,
            "provider": observation.provider,
            "tool": tool,
            "latency_ms": round(latency_ms, 1),
            "success": success,
            "arg_len": arg_len,
            "result_len": result_len,
            **(search or {}),
        },
    )


def capture_model_error(
    observation: StreamObservation | None,
    *,
    error_type: str,
    status_code: int | None = None,
) -> None:
    if observation is None:
        return
    capture(
        observation.distinct_id,
        "model_error",
        {
            "response_id": observation.response_id,
            "model": observation.model,
            "provider": observation.provider,
            "error_type": error_type,
            "status_code": status_code,
        },
    )


def capture_model_fallback(
    observation: StreamObservation | None,
    *,
    from_model: str,
    to_model: str,
    reason: str,
) -> None:
    if observation is None:
        return
    capture(
        observation.distinct_id,
        "model_fallback",
        {
            "response_id": observation.response_id,
            "from_model": from_model,
            "to_model": to_model,
            "reason": reason,
        },
    )


def stream_sync_gen_as_sse(
    gen: Generator[str | AIMessageChunk],
) -> StreamingResponse:
    async def source() -> AsyncGenerator[str | AIMessageChunk]:
        advance: asyncio.Task[object] | None = None
        primary: BaseException | None = None

        async def settle(task: asyncio.Task[object]) -> object:
            while True:
                try:
                    with anyio.CancelScope(shield=True):
                        return await asyncio.shield(task)
                except anyio.get_cancelled_exc_class(), GeneratorExit:
                    if task.done():
                        return task.result()

        try:
            while True:
                advance = asyncio.create_task(
                    asyncio.to_thread(next, gen, _SENTINEL),
                )
                try:
                    chunk = await asyncio.shield(advance)
                except BaseException as exc:
                    primary = exc
                    with suppress(BaseException):
                        await settle(advance)
                    raise
                finally:
                    advance = None
                if chunk is _SENTINEL:
                    break
                yield cast("str | AIMessageChunk", chunk)
        except BaseException as exc:
            primary = exc
            raise
        finally:
            try:
                if advance is not None:
                    try:
                        await settle(advance)
                    except BaseException:
                        if primary is None:
                            raise
                gen.close()
            except BaseException:
                if primary is None:
                    raise

    async def async_token_gen() -> AsyncGenerator[str]:
        streamed = False
        try:
            async with closing_stream(source()) as stream:
                async for chunk in stream:
                    if isinstance(chunk, AIMessageChunk):
                        reasoning = _chunk_reasoning(chunk)
                        if reasoning:
                            yield thinking_event(reasoning)
                        text = _chunk_text(chunk)
                    else:
                        text = str(chunk)
                    if not text:
                        continue
                    streamed = True
                    yield token_event(text)
            if not streamed:
                yield error_event("no_answer", _NO_ANSWER_MSG)
            yield DONE_EVENT
        # ruff: ignore[BLE001] -- the sync stream boundary must emit a safe error for every provider failure
        except Exception as exc:
            logger.log(
                logging.ERROR,
                "Sync token streaming failed error_type=%s",
                type(exc).__name__,
            )
            if streamed:
                yield error_event("interrupted", _INTERRUPTED_MSG)
            else:
                yield error_event("agent_error", _ERROR_MSG)
            yield DONE_EVENT

    return StreamingResponse(async_token_gen(), media_type="text/event-stream")


def content_to_text(content: object) -> str:
    """Plain text of a message's content; non-text blocks (tool calls, reasoning) yield ''."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""

    parts: list[str] = []
    for part in content:
        if isinstance(part, dict):
            parts.append(str(part.get("text", "")))
        elif isinstance(part, str):
            parts.append(part)
    return "".join(parts)


def _chunk_text(message: AIMessageChunk) -> str:
    """The plain text of an AIMessageChunk; '' for tool-call/non-text content blocks."""
    return content_to_text(message.content)


def _chunk_reasoning(message: AIMessageChunk) -> str:
    """Reasoning text in an AIMessageChunk; '' if none."""
    parts: list[str] = []

    raw = message.content
    if isinstance(raw, list):
        for part in raw:
            if not isinstance(part, dict):
                continue
            kind = part.get("type")
            if kind == "thinking":
                parts.append(str(part.get("thinking", "")))
            elif kind == "reasoning":
                parts.extend(
                    str(summary.get("text", ""))
                    for summary in part.get("summary", []) or []
                    if isinstance(summary, dict)
                )

    extra = message.additional_kwargs.get("reasoning_content")
    if isinstance(extra, str):
        parts.append(extra)

    details = message.additional_kwargs.get("reasoning_details")
    if isinstance(details, list):
        parts.extend(
            detail["text"]
            for detail in details
            if isinstance(detail, dict)
            and detail.get("type") == "reasoning.text"
            and isinstance(detail.get("text"), str)
        )

    return "".join(parts)


def _accumulate_usage(usage: dict[str, int], output: object) -> None:
    """Fold one ``on_chat_model_end`` message's token counts into ``usage``.

    Accumulates across the answer and any tool-loop turns; providers that omit
    ``usage_metadata`` (e.g. the GPU-API path) add nothing.
    """
    metadata = getattr(output, "usage_metadata", None)
    if not metadata:
        return
    usage["input"] += metadata.get("input_tokens") or 0
    usage["output"] += metadata.get("output_tokens") or 0
    # Derive total from the parts so the shown counts always reconcile.
    usage["total"] = usage["input"] + usage["output"]
    input_details = metadata.get("input_token_details") or {}
    output_details = metadata.get("output_token_details") or {}
    usage["cache_read"] = usage.get("cache_read", 0) + (
        input_details.get("cache_read") or 0
    )
    # Claude reports the tokens it wrote under one of these keys, by cache lifetime.
    usage["cache_write"] = (
        usage.get("cache_write", 0)
        + (input_details.get("cache_creation") or 0)
        + (input_details.get("ephemeral_5m_input_tokens") or 0)
    )
    usage["reasoning"] = usage.get("reasoning", 0) + (
        output_details.get("reasoning") or 0
    )


def _finish_reason(output: object) -> str:
    """A normalised finish/stop reason from a chat-model end message, or "" if absent."""
    metadata = getattr(output, "response_metadata", None)
    if not isinstance(metadata, dict):
        return ""
    raw = metadata.get("finish_reason") or metadata.get("stop_reason") or ""
    mapping = {
        "length": "length",
        "max_tokens": "length",
        "model_length": "length",
        "content_filter": "content_filter",
        "stop": "stop",
        "end_turn": "stop",
        "stop_sequence": "stop",
        "tool_calls": "tool_calls",
        "tool_use": "tool_calls",
    }
    return mapping.get(str(raw), str(raw))


# create_agent compiles a high step limit, but a config passed at run time falls back
# to LangChain's default of 25 graph steps. The agent takes several steps per model
# turn, so 25 cut answers off after four or five tool rounds; the model and tool call
# limits in app.llms.tools are what should end a run.
AGENT_RECURSION_LIMIT = 200


async def create_agent_token_generator[ResponseT](
    agent: CompiledStateGraph[
        AgentState[ResponseT], None, InputAgentState, OutputAgentState[ResponseT]
    ],
    messages: list[BaseMessage],
    observation: StreamObservation | None = None,
    *,
    emit_reasoning: bool = True,
) -> AsyncGenerator[str]:
    """Stream an agent run as SSE, mapping `astream_events` onto the protocol: each
    tool run becomes a `tool_call`/`tool_result` pair (plus a legacy `status`), text
    written around tool calls is kept, and search results extend a cumulative
    `sources` event."""
    streamed_text = False
    # Text resuming after a tool call starts a new paragraph, so clients that render
    # one text stream and the stored answer do not fuse it onto earlier text.
    tool_since_text = False
    per_search: list[list[RetrievalSourcePayload]] = []
    usage = (
        observation.usage
        if observation is not None
        else {"input": 0, "output": 0, "total": 0}
    )
    tool_runs: dict[str, tuple[str, float, int, object]] = {}
    model_timing = (
        observation.model_timing if observation is not None else ModelTiming()
    )
    answer: list[str] = []
    status_checked = False
    emails = EmailGuard()
    for message in messages:
        emails.learn(content_to_text(message.content))

    def show(text: str) -> str:
        nonlocal streamed_text
        streamed_text = True
        if observation is not None:
            observation.answer_chars += len(text)
        answer.append(text)
        return token_event(text)

    try:
        agent_input = InputAgentState(
            messages=[message.model_dump() for message in messages],
        )
        async with closing_stream(
            agent.astream_events(
                agent_input,
                {
                    "configurable": {"thread_id": "default"},
                    "recursion_limit": AGENT_RECURSION_LIMIT,
                },
                version="v2",
            ),
        ) as events:
            async for event in events:
                kind = event["event"]
                if kind == "on_tool_start":
                    tool_input = event["data"].get("input")
                    tool_runs[event["run_id"]] = (
                        event["name"],
                        time.perf_counter(),
                        _content_len(tool_input),
                        tool_input,
                    )
                    if rest := emails.flush():
                        yield show(rest)
                    tool_since_text = streamed_text
                    yield status_event(stage="retrieve", tool=event["name"])
                    yield tool_call_event(
                        call_id=event["run_id"],
                        name=event["name"],
                        label=_tool_label(event["name"], tool_input),
                        tool_input=tool_input if isinstance(tool_input, dict) else {},
                    )
                    continue

                if kind in ("on_tool_end", "on_tool_error"):
                    started = tool_runs.pop(event["run_id"], None)
                    if started is not None:
                        name, start, arg_len, tool_input = started
                        is_error = kind == "on_tool_error"
                        output = None if is_error else event["data"].get("output")
                        emails.learn(_tool_text(output))
                        artifact = _tool_artifact(output)
                        succeeded = (
                            not is_error
                            and _tool_succeeded(output)
                            and artifact.get("failed") is not True
                        )
                        status_checked = status_checked or (
                            succeeded and name == SERVICE_STATUS_TOOL
                        )
                        found = _search_sources(artifact)
                        latency_ms = (time.perf_counter() - start) * 1000.0
                        capture_tool_called(
                            observation,
                            tool=name,
                            latency_ms=latency_ms,
                            success=succeeded,
                            arg_len=arg_len,
                            result_len=_content_len(output),
                            search=(
                                {
                                    "hit": artifact.get("hit") is True,
                                    "source_count": len(found),
                                }
                                if "hit" in artifact
                                else None
                            ),
                        )
                        if observation is not None:
                            observation.tool_call_count += 1
                            observation.tool_names.add(name)
                            observation.tool_runs.append(
                                ToolRun(name=name, ms=latency_ms, ok=succeeded),
                            )
                            if artifact.get("hit") is True:
                                observation.search_hit = True
                            query = artifact.get("query")
                            if succeeded and isinstance(query, str):
                                observation.searches.append(
                                    SearchAttempt(
                                        query=query,
                                        hit=artifact.get("hit") is True,
                                        weak=artifact.get("weak") is True,
                                        top_score=_float_or_none(
                                            artifact.get("top_score"),
                                        ),
                                    ),
                                )
                            context_chars = artifact.get("context_chars")
                            if isinstance(context_chars, int):
                                observation.context_chars += context_chars
                        summary = artifact.get("summary")
                        if not succeeded:
                            summary = _TOOL_FAILED_SUMMARY
                            logger.warning(
                                "agent.tool_failed tool=%s error_type=%s",
                                name,
                                _tool_error_type(event["data"].get("error"), output),
                            )
                        elif not isinstance(summary, str):
                            summary = ""
                        yield tool_result_event(
                            call_id=event["run_id"],
                            name=name,
                            ok=succeeded,
                            summary=summary,
                            output=(
                                _tool_output_text(output)
                                if settings.AGENT_STREAM_TOOL_OUTPUT
                                else None
                            ),
                        )
                        if found:
                            per_search.append(found)
                            sources = _interleave_sources(per_search)
                            if observation is not None:
                                observation.sources = sources
                            yield sources_event(sources)
                        widgets = (
                            await with_english_names(
                                build_widgets(name, tool_input, output)
                            )
                            if succeeded
                            else []
                        )
                        for widget in widgets:
                            # Announcement and course lookups also run for questions
                            # they do not answer, so only the other cards count.
                            if (
                                observation is not None
                                and widget["type"] not in _BROAD_LOOKUP_WIDGETS
                            ):
                                observation.tool_answered = True
                            yield widget_event(event["run_id"], widget)
                    continue

                if kind == "on_chat_model_start":
                    model_timing.start()
                    continue

                if kind == "on_chat_model_end":
                    output = event["data"].get("output")
                    model_timing.end(output)
                    _accumulate_usage(usage, output)
                    if observation is not None:
                        reason = _finish_reason(output)
                        if reason:
                            observation.finish_reason = reason
                    continue

                if kind != "on_chat_model_stream":
                    continue

                chunk = event["data"].get("chunk")
                if not isinstance(chunk, AIMessageChunk):
                    continue

                reasoning = _chunk_reasoning(chunk) if emit_reasoning else ""
                if reasoning:
                    yield thinking_event(reasoning)

                text = _chunk_text(chunk)
                if not text:
                    continue

                model_timing.text()
                if tool_since_text:
                    tool_since_text = False
                    text = "\n\n" + text.lstrip()
                if ready := emails.feed(text):
                    yield show(ready)

        if rest := emails.flush():
            yield show(rest)
        if not streamed_text:
            yield RESET_EVENT
            yield error_event("no_answer", _NO_ANSWER_MSG)
        # An answer that looked the status up already says it.
        elif not status_checked and (note := await down_sites_note("".join(answer))):
            yield token_event(f"\n\n{note}")
        if any(usage.values()):
            yield meta_event({"tokens": usage})
        yield DONE_EVENT

    # ruff: ignore[BLE001] -- the async stream boundary must emit a safe error for every provider failure
    except Exception as exc:
        status_code = _error_status_code(exc)
        if observation is not None:
            observation.error_status_code = status_code
        logger.log(
            logging.ERROR,
            "Agent streaming failed error_type=%s status_code=%s",
            type(exc).__name__,
            status_code,
        )
        capture_model_error(
            observation,
            error_type=type(exc).__name__,
            status_code=status_code,
        )
        if rest := emails.flush():
            yield show(rest)
        # Tokens already streamed: a fresh "try again" would contradict the partial answer.
        if streamed_text:
            yield error_event("interrupted", _INTERRUPTED_MSG)
        elif (
            observation is not None
            and observation.sponsored
            and status_code in _PROVIDER_LIMIT_STATUS_CODES
        ):
            yield RESET_EVENT
            yield sponsored_error_event(
                "free_tier_unavailable",
                SPONSORED_UNAVAILABLE_MSG,
            )
        else:
            yield RESET_EVENT
            yield error_event("agent_error", _ERROR_MSG)
        yield DONE_EVENT
