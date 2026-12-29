import functools
import logging
import re
import sysconfig
import time
import traceback
from pathlib import Path
from typing import Literal
from uuid import UUID

from fastapi import FastAPI, Request
from posthog import Posthog
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.utils.request_id import assign_request_id
from app.utils.settings import Settings
from app.utils.test_traffic import is_test_traffic, request_from

logger = logging.getLogger(__name__)

_SERVICE = "chat-bot-api"

_DISTINCT_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")
_SESSION_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")

# Bound SDK uploads so a slow PostHog cannot stall requests or shutdown.
_UPLOAD_TIMEOUT_S = 3
_UPLOAD_MAX_RETRIES = 1
_SHUTDOWN_FLUSH_TIMEOUT_S = 2

# The directory holding the ``app`` package; frame paths are reported relative to it.
_APP_ROOT = Path(__file__).resolve().parents[2]


def safe_distinct_id(raw: str | None, fallback: str) -> str:
    """The caller-supplied analytics id if it is a short opaque token, else ``fallback``.

    The header is untrusted: bounding length and charset stops a caller injecting PII,
    smuggling free text, or exploding person cardinality.
    """
    if raw is None:
        return fallback
    candidate = raw.strip()
    if _DISTINCT_ID_RE.fullmatch(candidate):
        return candidate
    return fallback


def safe_session_id(raw: str | None) -> str | None:
    """The caller-supplied PostHog session id if it is a short opaque token."""
    if raw is None:
        return None
    candidate = raw.strip()
    if _SESSION_ID_RE.fullmatch(candidate):
        return candidate
    return None


class _State:
    client: Posthog | None = None

    def __init__(self) -> None:
        self.revisions: dict[str, str] = {}
        self.feedback_survey: tuple[str, str] | None = None


_state = _State()


def init_posthog(settings: Settings) -> None:
    _state.revisions = {
        key: value
        for key, value in {
            "app_revision": settings.APP_REVISION,
            "document_corpus_revision": settings.RAG_SYNC_EXPECTED_SOURCE_COMMIT,
        }.items()
        if re.fullmatch(r"[0-9a-f]{40}", value)
    }
    survey_id = settings.POSTHOG_FEEDBACK_SURVEY_ID.strip()
    question_id = settings.POSTHOG_FEEDBACK_QUESTION_ID.strip()
    _state.feedback_survey = (
        (survey_id, question_id) if survey_id and question_id else None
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
    # Test questions would count as use and as billed AI events. The scripts print the
    # questions that fail, so only unhandled exceptions are reported.
    if client is None or (is_test_traffic() and event != "$exception"):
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


ChatPreparationPhase = Literal["credentials", "admission", "context", "agent_setup"]
ChatPreparationOutcome = Literal["denied", "error", "client_disconnect"]
ChatPreparationReason = Literal[
    "credential_required",
    "free_tier_unavailable",
    "preparation_failed",
    "cancelled",
    "invalid_conversation_id",
    "missing_conversation_id",
]


def capture_chat_pre_stream_outcome(
    response_id: UUID,
    *,
    phase: ChatPreparationPhase,
    outcome: ChatPreparationOutcome,
    reason: ChatPreparationReason,
    distinct_id: str | None = None,
) -> None:
    """Request-scoped, content-free terminal preparation telemetry.

    ``distinct_id`` is the raw ``X-Distinct-Id`` header; like ``chat_request`` it is
    used only when it is a safe opaque token, else the response id stands in.
    """
    if (
        not isinstance(response_id, UUID)
        or phase not in {"credentials", "admission", "context", "agent_setup"}
        or (outcome, reason)
        not in {
            ("denied", "credential_required"),
            ("denied", "free_tier_unavailable"),
            ("denied", "invalid_conversation_id"),
            ("denied", "missing_conversation_id"),
            ("error", "preparation_failed"),
            ("client_disconnect", "cancelled"),
        }
    ):
        return
    capture(
        safe_distinct_id(distinct_id, str(response_id)),
        "chat_pre_stream_outcome",
        {
            "response_id": str(response_id),
            "phase": phase,
            "outcome": outcome,
            "reason": reason,
            "$process_person_profile": False,
        },
    )


def capture_sponsored_event(
    distinct_id: str,
    event: str,
    *,
    response_id: str,
    mode: str,
    client_interface: str,
    outcome: str | None = None,
    admission_reason: str | None = None,
    denial_reason: str | None = None,
    provider_failure: bool | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    total_tokens: int | None = None,
    remaining_user_requests: int | None = None,
    remaining_global_requests: int | None = None,
) -> None:
    """Capture aggregate sponsored-chat metrics without user content or credentials."""
    properties: dict[str, object] = {
        "response_id": response_id,
        "mode": mode,
        "client_interface": client_interface,
    }
    optional_fields = {
        "outcome": outcome,
        "admission_reason": admission_reason,
        "denial_reason": denial_reason,
        "provider_failure": provider_failure,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "remaining_user_requests": remaining_user_requests,
        "remaining_global_requests": remaining_global_requests,
    }
    properties.update(
        {key: value for key, value in optional_fields.items() if value is not None},
    )
    capture(distinct_id, event, properties)


def capture_feedback_survey(
    *,
    feedback_id: UUID,
    response_id: UUID,
    feedback_type: Literal["like", "dislike"],
) -> None:
    """Send a rating as a PostHog survey answer, which LLM traces show as feedback.

    The submission id is the stored row's id, which a changed vote keeps, so the new
    rating replaces the old one while other raters of the same answer stay separate.
    """
    if _state.feedback_survey is None:
        return
    survey_id, question_id = _state.feedback_survey
    capture(
        "feedback",
        "survey sent",
        {
            "$survey_id": survey_id,
            f"$survey_response_{question_id}": 1 if feedback_type == "like" else 2,
            "$survey_submission_id": str(feedback_id),
            "$survey_completed": True,
            "$ai_trace_id": str(response_id),
        },
    )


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


def shutdown_posthog() -> None:
    client = _state.client
    if client is None:
        return

    client.flush(timeout_seconds=_SHUTDOWN_FLUSH_TIMEOUT_S)
    client.shutdown()


def _request_path_template(scope: Scope) -> str:
    route = scope.get("route")
    return getattr(route, "path", None) or "unmatched"


def capture_request_exception(request: Request, exc: Exception) -> None:
    """Report an unhandled request exception (path/method metadata only, redacted body)."""
    capture_exception(
        exc,
        properties={
            "path": _request_path_template(request.scope),
            "method": request.method,
        },
    )


# Extreme-noise paths kept out of request_completed to control event volume.
_SKIP_PATHS: frozenset[str] = frozenset(
    {"/docs", "/redoc", "/openapi.json", "/favicon.ico"},
)
_SKIP_PREFIXES: tuple[str, ...] = ("/health",)
# Route templates whose successful requests are not reported (failures always are).
_QUIET_ROUTE_PREFIXES: tuple[str, ...] = ("/chat/state/",)


def _request_outcome(status_code: int) -> str:
    if status_code >= 500:
        return "server_error"
    if status_code >= 400:
        return "client_error"
    return "ok"


class _RequestTrackingMiddleware:
    """Emit a ``request_completed`` PostHog event per HTTP request (metadata only).

    Successful (status < 400) requests to the quiet route prefixes are not reported.

    A pure ASGI middleware, not BaseHTTPMiddleware, so it never buffers the SSE chat body:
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
        client = scope.get("client")
        assign_request_id()
        with request_from(client[0] if client else None):
            await self._track(scope, receive, send)

    async def _track(self, scope: Scope, receive: Receive, send: Send) -> None:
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
            template = _request_path_template(scope)
            # Successful internal conversation-state calls are noise (the web app
            # hits them on every page load); failures are always reported.
            if status_code >= 400 or not template.startswith(_QUIET_ROUTE_PREFIXES):
                capture(
                    safe_distinct_id(Headers(scope=scope).get("x-distinct-id"), "api"),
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
