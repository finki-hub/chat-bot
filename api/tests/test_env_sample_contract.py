"""Keep the documented sample and Compose defaults aligned with code defaults.

A stale `.env.sample` silently overrides the code default for anyone following
the README (`cp .env.sample .env`), which is how the reranker context floor was
regressed once already.
"""

import re
from pathlib import Path

from app.utils.settings import Settings

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_PATH = REPO_ROOT / ".env.sample"
COMPOSE_PATHS = (REPO_ROOT / "compose.yaml", REPO_ROOT / "compose.prod.yaml")

# Values a deployment inherits from the sample/Compose unless deliberately tuned.
# Secrets and example-only entries are excluded.
_TUNING_KEYS = (
    "CHAT_HISTORY_MAX_TURNS",
    "DATABASE_POOL_MAX_SIZE",
    "DATABASE_POOL_MIN_SIZE",
    "DIPLOMA_RERANKER_MIN_SCORE",
    "RERANKER_MIN_SCORE",
    "SOURCE_RERANKER_MIN_SCORE",
    "SPONSORED_DAILY_USER_LIMIT",
    "SPONSORED_MAX_OUTPUT_TOKENS",
    "SPONSORED_REQUEST_LEASE_SECONDS",
    "WEB_SEARCH_DAILY_LIMIT",
)


def _default(key: str) -> str:
    return str(Settings.model_fields[key].default)


def _sample_values() -> dict[str, str]:
    values: dict[str, str] = {}
    for line in SAMPLE_PATH.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        values[key] = value.strip().strip("'\"")
    return values


def _compose_defaults(path: Path) -> dict[str, set[str]]:
    text = "\n".join(
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("#")
    )
    defaults: dict[str, set[str]] = {}
    for key in _TUNING_KEYS:
        values = re.findall(rf"(?m)^\s*{key}:\s*\$\{{{key}:-([^}}]+)\}}", text)
        if values:
            defaults[key] = set(values)
    return defaults


def test_env_sample_tuning_values_match_code_defaults() -> None:
    sample = _sample_values()
    missing = set(_TUNING_KEYS) - sample.keys()
    assert missing == set(), f".env.sample is missing tuning keys: {sorted(missing)}"
    mismatches = {
        key: sample[key] for key in _TUNING_KEYS if sample[key] != _default(key)
    }

    assert mismatches == {}, (
        f".env.sample overrides code defaults: {mismatches}; "
        "update the sample or the Settings default deliberately"
    )


def test_compose_tuning_defaults_match_code_defaults() -> None:
    for compose_path in COMPOSE_PATHS:
        defaults = _compose_defaults(compose_path)
        missing = set(_TUNING_KEYS) - defaults.keys()
        assert missing == set(), (
            f"{compose_path.name} is missing tuning defaults: {sorted(missing)}"
        )
        mismatches = {
            key: values for key, values in defaults.items() if values != {_default(key)}
        }
        assert mismatches == {}, (
            f"{compose_path.name} defaults differ from Settings: {mismatches}"
        )
