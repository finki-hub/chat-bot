import functools
import logging
import re
import sysconfig
import time
import traceback
from pathlib import Path

import torch
from fastapi import FastAPI, Request
from posthog import Posthog
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.utils.settings import Settings

logger = logging.getLogger(__name__)

_SERVICE = "chat-bot-gpu-api"

_RESPONSE_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")

# Bound SDK uploads so a slow PostHog cannot stall requests or shutdown.
_UPLOAD_TIMEOUT_S = 3
_UPLOAD_MAX_RETRIES = 1
_SHUTDOWN_FLUSH_TIMEOUT_S = 2

# The directory holding the ``app`` package; frame paths are reported relative to it.
_APP_ROOT = Path(__file__).resolve().parents[2]


def safe_response_id(raw: str | None) -> str | None:
    if raw is None:
        return None
    candidate = raw.strip()
    return candidate if _RESPONSE_ID_RE.fullmatch(candidate) else None


def safe_distinct_id(raw: str | None) -> str | None:
    if raw is None:
        return None
    candidate = raw.strip()
    return candidate if _RESPONSE_ID_RE.fullmatch(candidate) else None


class _State:
    client: Posthog | None = None

    def __init__(self) -> None:
        self.revisions: dict[str, str] = {}


_state = _State()


def init_analytics(settings: Settings) -> None:
    _state.revisions = (
        {"app_revision": settings.APP_REVISION}
        if re.fullmatch(r"[0-9a-f]{40}", settings.APP_REVISION)
        else {}
    )
    if not settings.POSTHOG_KEY:
        return

    _state.client = Posthog(
        host=settings.POSTHOG_HOST,
        project_api_key=settings.POSTHOG_KEY,
        timeout=_UPLOAD_TIMEOUT_S,
        capture_ai_timeout=_UPLOAD_TIMEOUT_S,
        max_retries=_UPLOAD_MAX_RETRIES,
    )


def capture(
    distinct_id: str,
    event: str,
    properties: dict[str, object] | None = None,
) -> None:
    client = _state.client
    if client is None:
        return

    try:
        # PostHog ingests $ai_* events only on the AI lane; others on analytics.
        send = client.capture_ai if event.startswith("$ai_") else client.capture
        send(
            distinct_id=distinct_id,
            event=event,
            properties={
                **{
                    key: value
                    for key, value in (properties or {}).items()
                    if key
                    not in {
                        "app_revision",
                        "document_corpus_revision",
                        "corpus_revision",
                    }
                },
                "service": _SERVICE,
                **_state.revisions,
                # Server events are never person-processed; distinct ids only stitch.
                "$process_person_profile": False,
            },
        )
    except Exception:
        logger.exception("PostHog capture failed (event=%s)", event)


def _exception_type(exc: BaseException) -> str:
    kind = type(exc)
    module = kind.__module__
    if not module or module == "builtins":
        return kind.__qualname__
    return f"{module}.{kind.__qualname__}"


@functools.cache
def _library_roots() -> tuple[Path, ...]:
    roots = {
        Path(value).resolve()
        for key in ("purelib", "platlib", "stdlib", "platstdlib")
        if (value := sysconfig.get_paths().get(key))
    }
    return tuple(sorted(roots, key=lambda root: len(root.parts), reverse=True))


@functools.lru_cache(maxsize=1024)
def _frame_location(raw_path: str) -> tuple[str, bool]:
    """A frame's path relative to the app root or library root, and whether it is app code.

    Absolute paths are never sent: they can carry host or user names.
    """
    try:
        path = Path(raw_path).resolve()
    except OSError, ValueError:
        return Path(raw_path).name, False
    if path.is_relative_to(_APP_ROOT):
        relative = path.relative_to(_APP_ROOT).as_posix()
        if relative.startswith("app/"):
            return relative, True
    for root in _library_roots():
        if path.is_relative_to(root):
            return path.relative_to(root).as_posix(), False
    return path.name, False


def _exception_frames(exc: BaseException) -> list[dict[str, object]]:
    """Frames in PostHog's SDK shape: location only, no source lines or locals."""
    frames: list[dict[str, object]] = []
    for frame, lineno in traceback.walk_tb(exc.__traceback__):
        filename, in_app = _frame_location(frame.f_code.co_filename)
        frames.append(
            {
                "platform": "python",
                "filename": filename,
                "function": frame.f_code.co_qualname,
                "lineno": lineno,
                "in_app": in_app,
            },
        )
    return frames


def capture_exception(
    exc: BaseException,
    distinct_id: str = "server",
    properties: dict[str, object] | None = None,
) -> None:
    """Report an exception by type and code location only.

    The message, chained exceptions, source lines and locals are never sent, so the
    value is a constant. The fingerprint groups by type, route template (the ``path``
    property) and the deepest app frame, so different failures get their own issues.
    """
    exception_type = _exception_type(exc)
    frames = _exception_frames(exc)
    route = (properties or {}).get("path") or "unmatched"
    in_app_function = next(
        (frame["function"] for frame in reversed(frames) if frame["in_app"]),
        "unknown",
    )
    exception: dict[str, object] = {
        "type": exception_type,
        "value": "Redacted",
    }
    if frames:
        exception["stacktrace"] = {"type": "raw", "frames": frames}
    capture(
        distinct_id,
        "$exception",
        {
            **(properties or {}),
            "$exception_list": [exception],
            "$exception_fingerprint": f"{exception_type}:{route}:{in_app_function}",
            "$process_person_profile": False,
        },
    )


def shutdown_analytics() -> None:
    client = _state.client
    if client is None:
        return

    client.flush(timeout_seconds=_SHUTDOWN_FLUSH_TIMEOUT_S)
    client.shutdown()


def capture_chat_inference(
    request: Request,
    *,
    stage: str,
    ms: float,
    props: dict[str, object],
) -> None:
    """Record an embed/rerank stage as an LLM-analytics span on the chat's trace.

    With a chat trace id (``X-Response-Id``) the stage is emitted as a native
    ``$ai_embedding`` / ``$ai_span`` sharing that ``$ai_trace_id`` so it nests under the
    chat's trace in PostHog; only size/latency metadata is sent, never content
    (residency). Calls without a trace id (e.g. document fills) emit nothing here and
    are counted by ``request_completed`` instead.
    """
    trace_id = safe_response_id(request.headers.get("X-Response-Id"))
    if trace_id is None:
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"

    distinct_id = safe_distinct_id(request.headers.get("X-Distinct-Id")) or trace_id
    latency_s = round(ms / 1000.0, 4)

    if stage == "embed":
        properties: dict[str, object] = {
            "$ai_trace_id": trace_id,
            "$ai_provider": "gpu-api",
            "$ai_latency": latency_s,
            "device": device,
            **props,
        }
        model = props.get("model")
        if model is not None:
            properties["$ai_model"] = model
        capture(distinct_id, "$ai_embedding", properties)
        return

    capture(
        distinct_id,
        "$ai_span",
        {
            "$ai_trace_id": trace_id,
            "$ai_span_name": stage,
            "$ai_latency": latency_s,
            "$ai_input_state": dict(props),
            "$ai_output_state": {"reranked_documents": props.get("docs")},
            "device": device,
        },
    )


def capture_request_exception(request: Request, exc: Exception) -> None:
    """Report an unhandled request exception (path/method metadata only, redacted body)."""
    capture_exception(
        exc,
        properties={
            "path": getattr(request.scope.get("route"), "path", None) or "unmatched",
            "method": request.method,
        },
    )


# Extreme-noise paths kept out of request_completed to control event volume.
_SKIP_PATHS: frozenset[str] = frozenset(
    {"/docs", "/redoc", "/openapi.json", "/favicon.ico"},
)
_SKIP_PREFIXES: tuple[str, ...] = ("/health",)


def _request_outcome(status_code: int) -> str:
    if status_code >= 500:
        return "server_error"
    if status_code >= 400:
        return "client_error"
    return "ok"


class _RequestTrackingMiddleware:
    """Emit one ``request_completed`` PostHog event per HTTP request (metadata only).

    A pure ASGI middleware, not BaseHTTPMiddleware, so it never buffers a streaming body:
    it only reads the status off ``http.response.start`` and times the whole request. The
    matched route TEMPLATE is reported (never the raw path), so ids never leak and route /
    person cardinality stays bounded.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")
        if path in _SKIP_PATHS or path.startswith(_SKIP_PREFIXES):
            await self.app(scope, receive, send)
            return

        start = time.perf_counter()
        status_code = 500

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            trace_id = safe_response_id(Headers(scope=scope).get("x-response-id"))
            # A successful chat-traced call is already timed by its $ai_* event.
            if trace_id is None or status_code >= 400:
                route = scope.get("route")
                template = getattr(route, "path", None) or "unmatched"
                capture(
                    trace_id or "gpu-api",
                    "request_completed",
                    {
                        "route": template,
                        "method": scope.get("method", ""),
                        "status_code": status_code,
                        "duration_ms": round((time.perf_counter() - start) * 1000, 1),
                        "outcome": _request_outcome(status_code),
                    },
                )


def register_request_middleware(app: FastAPI) -> None:
    """Attach the request_completed middleware (added outermost to time the whole request)."""
    app.add_middleware(_RequestTrackingMiddleware)
