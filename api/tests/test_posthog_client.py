from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, create_autospec
from uuid import uuid4

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.testclient import TestClient
from posthog import Posthog

from app.llms import gpu_api
from app.utils import posthog_client
from app.utils.settings import Settings
from app.utils.test_traffic import request_from


@pytest.fixture
def client(monkeypatch):
    client = create_autospec(Posthog, instance=True)
    monkeypatch.setattr(posthog_client._state, "client", client)
    monkeypatch.setattr(posthog_client._state, "revisions", {})
    return client


def test_ai_events_use_ai_lane(client):
    posthog_client.capture("d", "$ai_generation", {"$ai_trace_id": "t"})
    posthog_client.capture("d", "chat_feedback")
    assert client.capture_ai.call_args.kwargs["event"] == "$ai_generation"
    assert client.capture.call_args.kwargs["event"] == "chat_feedback"


@pytest.mark.parametrize(
    "event", ["$ai_generation", "chat_request", "request_completed"]
)
def test_every_event_is_personless_even_if_caller_sets_the_flag(client, event):
    posthog_client.capture("d", event, {"$process_person_profile": True})
    send = client.capture_ai if event.startswith("$ai_") else client.capture
    assert send.call_args.kwargs["properties"]["$process_person_profile"] is False
    assert send.call_args.kwargs["distinct_id"] == "d"


def test_exception_payload_is_metadata_only(client):
    sentinel = "sk-secret person@example.test private prompt answer https://host/path?key=secret"
    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": sentinel,
            "headers": [],
            "route": SimpleNamespace(path="/chat/{id}"),
        }
    )

    # Code compiled under the app root stands in for an app frame.
    app_code: dict[str, Any] = {"sentinel": sentinel}
    exec(  # noqa: S102
        compile(
            "def handler():\n    raise RuntimeError(sentinel)\n",
            str(posthog_client._APP_ROOT / "app/api/fake.py"),
            "exec",
        ),
        app_code,
    )

    def fail():
        raise ValueError(sentinel)

    try:
        fail()
    except ValueError as cause:
        try:
            app_code["handler"]()
        except RuntimeError as exception:
            exception.__cause__ = cause
            posthog_client.capture_request_exception(request, exception)
    client.capture_exception.assert_not_called()
    call = client.capture.call_args.kwargs
    assert call["event"] == "$exception"
    (exception_entry,) = call["properties"]["$exception_list"]
    assert exception_entry["type"] == "RuntimeError"
    assert exception_entry["value"] == "Redacted"
    stacktrace = exception_entry["stacktrace"]
    assert stacktrace["type"] == "raw"
    assert stacktrace["frames"] == [
        {
            "platform": "python",
            "filename": "test_posthog_client.py",
            "function": "test_exception_payload_is_metadata_only",
            "lineno": stacktrace["frames"][0]["lineno"],
            "in_app": False,
        },
        {
            "platform": "python",
            "filename": "app/api/fake.py",
            "function": "handler",
            "lineno": 2,
            "in_app": True,
        },
    ]
    assert call["properties"]["$exception_fingerprint"] == (
        "RuntimeError:/chat/{id}:handler"
    )
    assert call["properties"]["path"] == "/chat/{id}"
    assert sentinel not in repr(call)
    assert str(posthog_client._APP_ROOT) not in repr(call)


class ProviderTimeoutError(Exception):
    pass


def test_exception_type_is_qualified_and_untraced_errors_still_group(client):
    posthog_client.capture_exception(ProviderTimeoutError("private"))
    properties = client.capture.call_args.kwargs["properties"]
    exception_type = f"{__name__}.ProviderTimeoutError"
    assert properties["$exception_list"] == [
        {"type": exception_type, "value": "Redacted"}
    ]
    assert properties["$exception_fingerprint"] == (
        f"{exception_type}:unmatched:unknown"
    )
    assert "private" not in repr(properties)


def test_unmatched_exception_route_never_uses_raw_path(client):
    request = Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/private@example.test",
            "headers": [],
        }
    )
    posthog_client.capture_request_exception(request, Exception("secret"))
    assert client.capture.call_args.kwargs["properties"]["path"] == "unmatched"


def test_request_tracking_uses_templates_and_bounds_unknown_routes(client):
    app = FastAPI()
    posthog_client.register_request_middleware(app)

    @app.get("/items/{item_id}")
    def item(item_id: str):
        return {}

    http = TestClient(app)
    http.get("/items/private@example.test?key=sk-secret")
    assert client.capture.call_args.kwargs["properties"]["route"] == "/items/{item_id}"
    http.get("/unknown/private@example.test?key=sk-secret")
    assert client.capture.call_args.kwargs["properties"]["route"] == "unmatched"
    assert "private@example.test" not in repr(client.capture.call_args_list)
    assert "sk-secret" not in repr(client.capture.call_args_list)


@pytest.mark.parametrize(
    ("method", "path", "status_code", "emitted"),
    [
        ("POST", "/chat/state/users", 200, False),
        ("GET", "/chat/state/users/abc", 200, False),
        ("POST", "/chat/state/users", 422, True),
        ("GET", "/chat/state/users/abc", 500, True),
        ("POST", "/chat/other", 200, True),
        ("GET", "/items/abc", 200, True),
        ("GET", "/items/abc", 404, True),
    ],
)
def test_successful_chat_state_requests_are_not_reported(
    client, method, path, status_code, emitted
):
    app = FastAPI()
    posthog_client.register_request_middleware(app)

    @app.api_route("/chat/state/users", methods=["POST"])
    @app.api_route("/chat/state/users/{user_id}", methods=["GET"])
    @app.api_route("/chat/other", methods=["POST"])
    @app.api_route("/items/{item_id}", methods=["GET"])
    def handler():
        return JSONResponse({}, status_code=status_code)

    TestClient(app).request(method, path)
    events = [
        call.kwargs
        for call in client.capture.call_args_list
        if call.kwargs["event"] == "request_completed"
    ]
    if not emitted:
        assert events == []
        return
    (event,) = events
    assert event["properties"]["status_code"] == status_code


@pytest.mark.parametrize(
    ("host", "events"),
    [
        ("127.0.0.1", {"$exception"}),
        ("::1", {"$exception"}),
        ("172.18.0.9", {"chat_request", "$exception", "request_completed"}),
    ],
)
def test_test_scripts_are_reported_only_when_they_fail(client, host, events):
    app = FastAPI()
    posthog_client.register_request_middleware(app)

    async def stream():
        posthog_client.capture("someone", "chat_request")
        posthog_client.capture_exception(ValueError())
        yield b""

    @app.post("/chat/")
    async def chat():
        return StreamingResponse(stream())

    TestClient(app, client=(host, 50000)).post("/chat/")

    assert {call.kwargs["event"] for call in client.capture.call_args_list} == events


@pytest.mark.parametrize(
    ("host", "forwarded"),
    [("127.0.0.1", {}), ("172.18.0.9", {"X-Response-Id": "abc"})],
)
def test_test_scripts_leave_no_trace_on_the_gpu_api(monkeypatch, host, forwarded):
    monkeypatch.setattr(gpu_api, "current_response_id", lambda: "abc")
    monkeypatch.setattr(gpu_api, "current_distinct_id", lambda: None)

    with request_from(host):
        assert gpu_api.forwarded_headers() == forwarded


def test_chat_state_exceptions_are_reported(client):
    app = FastAPI()
    posthog_client.register_request_middleware(app)

    @app.post("/chat/state/users")
    def boom():
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        TestClient(app).post("/chat/state/users")
    (event,) = [
        call.kwargs
        for call in client.capture.call_args_list
        if call.kwargs["event"] == "request_completed"
    ]
    assert event["properties"]["outcome"] == "server_error"
    assert event["properties"]["route"] == "/chat/state/users"


@pytest.mark.parametrize(
    "revision", ["", "A" * 40, "a" * 39, "a" * 41, "not-a-sha", " a" * 20]
)
def test_invalid_revisions_and_caller_spoofs_are_omitted(client, revision):
    posthog_client.init_posthog(
        Settings(
            APP_REVISION=revision,
            RAG_SYNC_EXPECTED_SOURCE_COMMIT=revision,
            POSTHOG_KEY="",
        )
    )
    posthog_client.capture(
        "test",
        "event",
        {
            "app_revision": "b" * 40,
            "document_corpus_revision": "c" * 40,
            "corpus_revision": "d" * 40,
        },
    )
    assert client.capture.call_args.kwargs["properties"] == {
        "service": "chat-bot-api",
        "$process_person_profile": False,
    }


def test_trusted_revisions_override_caller_and_do_not_claim_faq_snapshot(client):
    posthog_client.init_posthog(
        Settings(
            APP_REVISION="a" * 40,
            RAG_SYNC_EXPECTED_SOURCE_COMMIT="b" * 40,
            POSTHOG_KEY="",
        )
    )
    posthog_client.capture(
        "test",
        "event",
        {"app_revision": "c" * 40, "document_corpus_revision": "d" * 40},
    )
    assert client.capture.call_args.kwargs["properties"] == {
        "service": "chat-bot-api",
        "app_revision": "a" * 40,
        "document_corpus_revision": "b" * 40,
        "$process_person_profile": False,
    }


def test_capture_failures_do_not_interrupt_requests_and_shutdown_flushes(client):
    client.capture.side_effect = RuntimeError("offline")
    posthog_client.capture_exception(RuntimeError("private"))
    posthog_client.shutdown_posthog()
    client.flush.assert_called_once_with(timeout_seconds=2)
    client.shutdown.assert_called_once()


def test_client_uploads_are_bounded(monkeypatch):
    sdk = MagicMock()
    monkeypatch.setattr(posthog_client, "Posthog", sdk)
    monkeypatch.setattr(posthog_client._state, "client", None)
    posthog_client.init_posthog(Settings(POSTHOG_KEY="test-key"))
    kwargs = sdk.call_args.kwargs
    assert kwargs["timeout"] == 3
    assert kwargs["capture_ai_timeout"] == 3
    assert kwargs["max_retries"] == 1


def test_pre_stream_event_is_request_scoped_and_inherits_only_trusted_revisions(client):
    posthog_client.init_posthog(
        Settings(
            APP_REVISION="a" * 40,
            RAG_SYNC_EXPECTED_SOURCE_COMMIT="b" * 40,
            POSTHOG_KEY="",
        )
    )
    response_id = uuid4()
    posthog_client.capture_chat_pre_stream_outcome(
        response_id,
        phase="context",
        outcome="error",
        reason="preparation_failed",
    )
    assert client.capture.call_args.kwargs == {
        "distinct_id": str(response_id),
        "event": "chat_pre_stream_outcome",
        "properties": {
            "response_id": str(response_id),
            "phase": "context",
            "outcome": "error",
            "reason": "preparation_failed",
            "$process_person_profile": False,
            "service": "chat-bot-api",
            "app_revision": "a" * 40,
            "document_corpus_revision": "b" * 40,
        },
    }


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("anon-browser-id", "anon-browser-id"),
        ("person@example.test", None),
        (None, None),
    ],
)
def test_pre_stream_event_uses_safe_request_distinct_id(client, raw, expected):
    response_id = uuid4()
    posthog_client.capture_chat_pre_stream_outcome(
        response_id,
        phase="credentials",
        outcome="denied",
        reason="credential_required",
        distinct_id=raw,
    )
    assert client.capture.call_args.kwargs["distinct_id"] == (
        expected or str(response_id)
    )


@pytest.mark.parametrize("field", ["response_id", "phase", "outcome", "reason"])
def test_pre_stream_helper_rejects_untrusted_string_fields(client, field):
    fields: dict[str, Any] = {
        "response_id": uuid4(),
        "phase": "context",
        "outcome": "error",
        "reason": "preparation_failed",
    }
    fields[field] = "sk-secret person@example.test private prompt answer"
    posthog_client.capture_chat_pre_stream_outcome(**fields)
    client.capture.assert_not_called()


def test_pre_stream_helper_does_not_accept_extra_payload_or_revision_fields(client):
    fields: dict[str, Any] = {
        "response_id": uuid4(),
        "phase": "context",
        "outcome": "error",
        "reason": "preparation_failed",
        "payload": {
            "headers": {"key": "sk-secret"},
            "exception": RuntimeError("private"),
        },
        "app_revision": "c" * 40,
    }
    with pytest.raises(TypeError):
        posthog_client.capture_chat_pre_stream_outcome(**fields)
    client.capture.assert_not_called()


def test_pre_stream_capture_is_fail_open_without_per_request_flush(client):
    client.capture.side_effect = RuntimeError("offline")
    posthog_client.capture_chat_pre_stream_outcome(
        uuid4(),
        phase="credentials",
        outcome="denied",
        reason="credential_required",
    )
    client.flush.assert_not_called()
