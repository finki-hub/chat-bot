import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, create_autospec

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from posthog import Posthog

from app.utils.settings import Settings


@pytest.fixture
def analytics(monkeypatch):
    # These tests exercise telemetry only; no torch import or model initialization.
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
    )
    spec = importlib.util.spec_from_file_location(
        "gpu_analytics_under_test", Path(__file__).parents[1] / "app/utils/analytics.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(
        module._state, "client", create_autospec(Posthog, instance=True)
    )
    monkeypatch.setattr(module._state, "revisions", {})
    return module


@pytest.mark.parametrize("revision", ["", "A" * 40, "a" * 39, "a" * 41, "invalid"])
def test_invalid_or_spoofed_revision_is_omitted(analytics, revision):
    analytics.init_analytics(Settings(APP_REVISION=revision, POSTHOG_KEY=""))
    analytics.capture(
        "gpu",
        "event",
        {
            "app_revision": "b" * 40,
            "corpus_revision": "c" * 40,
            "document_corpus_revision": "d" * 40,
        },
    )
    assert analytics._state.client.capture.call_args.kwargs["properties"] == {
        "service": "chat-bot-gpu-api",
        "$process_person_profile": False,
    }


def test_exception_is_redacted_and_gpu_revision_is_trusted(analytics):
    analytics.init_analytics(Settings(APP_REVISION="a" * 40, POSTHOG_KEY=""))
    sentinel = "sk-secret person@example.test prompt answer https://private?key=secret"
    request = Request(
        {"type": "http", "method": "POST", "path": sentinel, "headers": []}
    )
    # Code compiled under the app root stands in for an app frame.
    app_code: dict[str, Any] = {"sentinel": sentinel}
    exec(  # ruff: ignore[S102]
        compile(
            "def embed():\n    raise RuntimeError(sentinel)\n",
            str(analytics._APP_ROOT / "app/api/fake.py"),
            "exec",
        ),
        app_code,
    )
    try:
        app_code["embed"]()
    except RuntimeError as exception:
        analytics.capture_request_exception(request, exception)
    client = analytics._state.client
    client.capture_exception.assert_not_called()
    call = client.capture.call_args.kwargs
    assert call["event"] == "$exception"
    assert call["properties"]["path"] == "unmatched"
    assert call["properties"]["app_revision"] == "a" * 40
    (exception_entry,) = call["properties"]["$exception_list"]
    assert exception_entry["type"] == "RuntimeError"
    assert exception_entry["value"] == "Redacted"
    assert exception_entry["stacktrace"]["type"] == "raw"
    assert exception_entry["stacktrace"]["frames"][-1] == {
        "platform": "python",
        "filename": "app/api/fake.py",
        "function": "embed",
        "lineno": 2,
        "in_app": True,
    }
    assert all(
        set(frame) == {"platform", "filename", "function", "lineno", "in_app"}
        for frame in exception_entry["stacktrace"]["frames"]
    )
    assert call["properties"]["$exception_fingerprint"] == (
        "RuntimeError:unmatched:embed"
    )
    assert sentinel not in repr(call)
    assert str(analytics._APP_ROOT) not in repr(call)


class ModelLoadError(Exception):
    pass


def test_exception_type_is_qualified_by_module(analytics):
    analytics.capture_exception(ModelLoadError("private"))
    properties = analytics._state.client.capture.call_args.kwargs["properties"]
    exception_type = f"{__name__}.ModelLoadError"
    assert properties["$exception_list"] == [
        {"type": exception_type, "value": "Redacted"}
    ]
    assert properties["$exception_fingerprint"] == (
        f"{exception_type}:unmatched:unknown"
    )


def test_inference_trace_is_preserved_and_failures_are_nonblocking(analytics):
    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/embed",
            "headers": [(b"x-response-id", b"opaque-response")],
        }
    )
    analytics.capture_chat_inference(
        request, stage="embed", ms=20, props={"model": "embedding-model", "count": 2}
    )
    client = analytics._state.client
    client.capture.assert_not_called()
    call = client.capture_ai.call_args.kwargs
    assert call["event"] == "$ai_embedding"
    assert call["properties"]["$ai_trace_id"] == "opaque-response"
    assert call["properties"]["$process_person_profile"] is False
    client.capture.side_effect = RuntimeError("offline")
    analytics.capture_exception(RuntimeError("private"))
    analytics.shutdown_analytics()
    client.flush.assert_called_once_with(timeout_seconds=2)
    client.shutdown.assert_called_once()


def test_client_uploads_are_bounded(analytics, monkeypatch):
    sdk = MagicMock()
    monkeypatch.setattr(analytics, "Posthog", sdk)
    analytics.init_analytics(Settings(POSTHOG_KEY="test-key"))
    kwargs = sdk.call_args.kwargs
    assert kwargs["timeout"] == 3
    assert kwargs["capture_ai_timeout"] == 3
    assert kwargs["max_retries"] == 1


def test_request_tracking_uses_templates_and_bounds_unknown_routes(analytics):
    app = FastAPI()
    analytics.register_request_middleware(app)

    @app.get("/items/{item_id}")
    def item(item_id: str):
        return JSONResponse({}, status_code=400)

    http = TestClient(app)
    client = analytics._state.client
    http.get("/items/private@example.test?key=sk-secret")
    assert client.capture.call_args.kwargs["properties"]["route"] == "/items/{item_id}"
    http.get("/unknown/private@example.test?key=sk-secret")
    assert client.capture.call_args.kwargs["properties"]["route"] == "unmatched"
    assert "private@example.test" not in repr(client.capture.call_args_list)
    assert "sk-secret" not in repr(client.capture.call_args_list)


def test_inference_without_trace_emits_nothing(analytics):
    request = Request(
        {"type": "http", "method": "POST", "path": "/embed", "headers": []}
    )
    analytics.capture_chat_inference(request, stage="embed", ms=20, props={})
    client = analytics._state.client
    client.capture.assert_not_called()
    client.capture_ai.assert_not_called()


def _traced_app(analytics, status_code):
    app = FastAPI()
    analytics.register_request_middleware(app)

    @app.post("/embeddings/embed")
    def embed():
        return JSONResponse({}, status_code=status_code)

    return TestClient(app)


@pytest.mark.parametrize(
    ("headers", "status_code", "emitted"),
    [
        ({"X-Response-Id": "opaque-response"}, 200, False),
        ({"X-Response-Id": "opaque-response"}, 503, True),
        ({"X-Response-Id": "opaque-response"}, 422, True),
        ({"X-Response-Id": "not a safe id"}, 200, False),
        ({}, 200, False),
        ({}, 500, True),
    ],
)
def test_request_completed_only_reports_failed_calls(
    analytics, headers, status_code, emitted
):
    http = _traced_app(analytics, status_code)
    http.post("/embeddings/embed", headers=headers)
    events = [
        call.kwargs
        for call in analytics._state.client.capture.call_args_list
        if call.kwargs["event"] == "request_completed"
    ]
    if not emitted:
        assert events == []
        return
    (event,) = events
    assert event["properties"]["status_code"] == status_code
    assert event["distinct_id"] == (
        "opaque-response"
        if headers.get("X-Response-Id") == "opaque-response"
        else "gpu-api"
    )
