import json
import os
import subprocess
from pathlib import Path
from urllib.parse import urlunsplit

import pytest

type JsonValue = (
    dict[str, "JsonValue"] | list["JsonValue"] | str | int | float | bool | None
)

REPO_ROOT = Path(__file__).resolve().parents[2]
_GPU_API_SERVICE = "gpu-api"
_GPU_API_PORT = 8888
_AUTH_URL = urlunsplit(("http", "localhost:3000", "", "", ""))

_COMPOSE_ENVIRONMENT = {
    "API_KEY": "compose-test-api-key",
    "AUTH_SECRET": "compose-test-auth-secret",
    "AUTH_URL": _AUTH_URL,
    "CREDENTIAL_ENCRYPTION_KEY": "compose-test-credential-key",
    "GPU_API_URL": urlunsplit(
        ("http", f"{_GPU_API_SERVICE}:{_GPU_API_PORT}", "", "", ""),
    ),
    "LOG_LEVEL": "info",
    "PGADMIN_EMAIL": "compose-test@example.invalid",
    "PGADMIN_PASSWORD": "compose-test-password",
    "POSTGRES_DB": "compose_test",
    "POSTGRES_PASSWORD": "compose-test-password",
    "POSTGRES_PORT": "5432",
    "POSTGRES_USER": "compose_test",
    "RAG_SYNC_EXPECTED_BUNDLE_SHA256": "a" * 64,
    "RAG_SYNC_EXPECTED_SOURCE_COMMIT": "b" * 40,
    "RAG_SYNC_DEPLOYMENT_IDENTITY": "compose-test-rag-sync",
    "RAG_SYNC_RELEASES_DIR": "./test-rag-releases",
    "TZ": "UTC",
    "WORKERS": "1",
}


def _compose_object(value: JsonValue, label: str) -> dict[str, JsonValue]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise AssertionError(f"Expected {label} to be a JSON object")
    return value


def _render_compose(
    compose_file: str,
    extra_file: Path | None = None,
) -> dict[str, JsonValue]:
    command = ["docker", "compose", "-f", compose_file]
    if extra_file is not None:
        command.extend(("-f", str(extra_file)))
    command.extend(("config", "--format", "json"))

    # Preserve the caller's environment so Docker can discover its CLI plugins
    # (notably on Windows/Docker Desktop), but override every Compose input the
    # test controls and drop ambient Compose state.
    ambient = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("COMPOSE_")
    }
    environment = {**ambient, **_COMPOSE_ENVIRONMENT}

    result = subprocess.run(  # noqa: S603
        command,
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        env=environment,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    rendered: dict[str, JsonValue] = json.loads(result.stdout)
    return _compose_object(rendered, "Compose configuration")


def _assert_embedding_worker_contract(
    compose_file: str,
    *,
    extra_file: Path | None = None,
) -> None:
    rendered = _render_compose(compose_file, extra_file)
    services = _compose_object(rendered["services"], "services")
    api = _compose_object(services["api"], "api service")
    worker = _compose_object(services["embedding-worker"], "embedding worker service")

    assert worker["command"] == ["python", "-m", "app.embedding_worker"]
    depends_on = _compose_object(worker["depends_on"], "worker dependencies")
    database_dependency = _compose_object(depends_on["db"], "database dependency")
    assert database_dependency["condition"] == "service_healthy"
    assert worker["restart"] == "unless-stopped"
    healthcheck = _compose_object(worker["healthcheck"], "worker health check")
    assert healthcheck["test"] == [
        "CMD-SHELL",
        'test -n "$$(find /run/embedding-worker-heartbeat -mmin -3)"',
    ]
    assert "ports" not in worker
    assert "volumes" not in worker
    assert "working_dir" not in worker
    assert worker["networks"] == api["networks"]
    assert worker.get("pull_policy") == api.get("pull_policy")

    api_environment = _compose_object(api["environment"], "API environment")
    worker_environment = _compose_object(worker["environment"], "worker environment")
    expected_environment_keys = {
        "DATABASE_POOL_MAX_SIZE",
        "DATABASE_POOL_MIN_SIZE",
        "DATABASE_URL",
        "GPU_API_URL",
        "LOG_LEVEL",
        "TZ",
    }
    assert set(worker_environment) == expected_environment_keys
    assert {key: worker_environment[key] for key in expected_environment_keys} == {
        key: api_environment[key] for key in expected_environment_keys
    }

    if compose_file == "compose.yaml":
        api_build = _compose_object(api["build"], "API build")
        worker_build = _compose_object(worker["build"], "worker build")
        assert worker_build == api_build
        assert isinstance(worker_build["context"], str)
        assert worker_build["context"].replace("\\", "/").endswith("/api")
        assert worker_build["dockerfile"] == "Dockerfile"
        assert worker["image"] == api["image"] == "finki-hub/chat-bot-api:latest"
        assert worker["pull_policy"] == api["pull_policy"] == "never"
    else:
        assert "build" not in worker
        assert (
            worker["image"] == api["image"] == ("ghcr.io/finki-hub/chat-bot-api:latest")
        )


def _compose_is_available() -> bool:
    """True when this machine has a working Docker Compose v2 CLI."""
    try:
        result = subprocess.run(  # noqa: S603
            ["docker", "compose", "version"],  # noqa: S607
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except FileNotFoundError, subprocess.TimeoutExpired:
        return False
    return result.returncode == 0


def test_compose_defines_embedding_worker_runtime_contract():
    # CI must fail rather than quietly lose this check.
    if not os.environ.get("CI") and not _compose_is_available():
        pytest.skip("requires Docker Compose v2 to render the compose files")

    override = os.environ.get("COMPOSE_TEST_OVERRIDE")
    extra_file = Path(override) if override else None

    for compose_file in ("compose.yaml", "compose.prod.yaml"):
        _assert_embedding_worker_contract(compose_file, extra_file=extra_file)
