from ipaddress import ip_address
from typing import Annotated, Final, Literal, Self
from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    StringConstraints,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings

from app.llms.model_catalog_policy import CURATED_CHAT_MODELS
from app.llms.models import Model
from app.llms.provider_credentials import ProviderName, provider_for_model

_API_KEY_DEFAULT: Final[str] = "your_api_key_here"
_MCP_API_KEY_DEFAULT: Final[str] = "SystemPass"
_CREDENTIAL_ENCRYPTION_KEY_DEFAULT: Final[str] = "your_byok_encryption_key_here"
OPENCODE_GO_BASE_URL: Final[str] = "https://opencode.ai/inference/go/v1"
McpTransport = Literal["streamable_http", "sse"]
# How api_key is sent: an X-Api-Key header or an Authorization bearer token.
McpAuth = Literal["api_key", "bearer"]
NonBlankString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


def is_opencode_go_base_url(base_url: str | None) -> bool:
    return base_url == OPENCODE_GO_BASE_URL


def _is_insecure_secret(value: str, default: str) -> bool:
    normalized = value.strip()
    return normalized in ("", default)


def _canonical_byok_base_url(value: str) -> str | None:
    parsed = urlsplit(value.strip())
    if parsed.scheme.lower() != "https" or parsed.hostname is None:
        return None
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        return None
    hostname = parsed.hostname.lower().rstrip(".")
    if hostname == "localhost" or hostname.endswith((".localhost", ".local")):
        return None
    try:
        address = ip_address(hostname)
    except ValueError:
        pass
    else:
        if not address.is_global:
            return None
    try:
        parsed_port = parsed.port
    except ValueError:
        return None
    port = f":{parsed_port}" if parsed_port is not None else ""
    path = parsed.path.rstrip("/")
    return f"https://{hostname}{port}{path}"


def _canonical_sponsored_base_url(value: str) -> str | None:
    try:
        parsed = urlsplit(value.strip())
        hostname = parsed.hostname
        if parsed.scheme.lower() != "https" or hostname is None:
            return None
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            return None
        parsed_port = parsed.port
    except ValueError:
        return None

    hostname = hostname.lower().rstrip(".")
    host = f"[{hostname}]" if ":" in hostname else hostname
    port = f":{parsed_port}" if parsed_port is not None else ""
    path = parsed.path.rstrip("/")
    return f"https://{host}{port}{path}"


class McpServerSettings(BaseModel):
    """Connection and tool exposure settings for one MCP server."""

    model_config = ConfigDict(frozen=True)

    name: NonBlankString
    url: NonBlankString
    transport: McpTransport
    api_key: str = ""
    auth: McpAuth = "api_key"
    allowed_tools: tuple[str, ...] = ()
    blocked_tools: tuple[str, ...] = ()


class Settings(BaseSettings):
    """
    Application settings.
    """

    APP_TITLE: str = "API"
    APP_DESCRIPTION: str = "API managing questions, links, and LLM interactions."
    API_VERSION: str = "1.0.0"

    LOG_LEVEL: str = "INFO"
    TZ: str = "Europe/Skopje"

    GPU_API_URL: str = "http://gpu-api:8888"
    DIPLOMAS_API_URL: str = "https://bachelors-api.finki-hub.com/diplomas"
    DIRECTUS_STAFF_URL: str = "https://data.finki-hub.com/items/staff"
    DIRECTUS_COURSES_URL: str = "https://data.finki-hub.com/items/courses"
    DIRECTUS_THESIS_STAFF_URL: str = (
        "https://data.finki-hub.com/items/bachelor_thesis_staff"
    )
    STAFF_CACHE_TTL: int = 3600
    # Minimum cross-encoder score (sentence-transformers CrossEncoder.predict applies a
    # sigmoid for num_labels=1 rerankers like bge-reranker-v2-m3, so scores are 0..1) a
    # candidate must clear to enter the final context. Long, multi-topic questions (real
    # student emails) score the right FAQ at 0.02-0.09 even when it ranks first, so 0.1
    # emptied their context; 0.03 fixed 17 of 49 such answers and broke none of 21 controls.
    RERANKER_MIN_SCORE: float = 0.03
    # Thesis similarity reranks short proposal texts and was not re-tuned with the above.
    DIPLOMA_RERANKER_MIN_SCORE: float = 0.03
    SOURCE_RERANKER_MIN_SCORE: float = 0.3
    # Adds each tool's output to its `tool_result` event so benchmarks can grade
    # answers against what the tools returned. Keep off in production.
    AGENT_STREAM_TOOL_OUTPUT: bool = False
    MCP_HTTP_URLS: str = ""
    MCP_SSE_URLS: str = ""
    MCP_SERVERS: list[McpServerSettings] = Field(default_factory=list)
    MCP_TOOLS_TTL: int = 3600
    # A list missing a failed server is kept this long, then that server is retried.
    MCP_DEGRADED_TOOLS_TTL: int = 300
    MCP_API_KEY: str = _MCP_API_KEY_DEFAULT

    API_KEY: str = _API_KEY_DEFAULT
    CREDENTIAL_ENCRYPTION_KEY: str = _CREDENTIAL_ENCRYPTION_KEY_DEFAULT
    DATABASE_URL: str = "postgresql://user:password@host:port/db"
    DATABASE_POOL_MIN_SIZE: int = Field(default=1, ge=0)
    DATABASE_POOL_MAX_SIZE: int = Field(default=10, ge=1)

    BYOK_ALLOWED_BASE_URLS: str = ""

    SPONSORED_MODEL_ENABLED: bool = False
    SPONSORED_MODEL_ID: NonBlankString = "gpt-6-luna"
    SPONSORED_MODEL_PROVIDER: ProviderName = "openai"
    SPONSORED_MODEL_API_KEY: SecretStr | None = None
    SPONSORED_MODEL_BASE_URL: str | None = None
    SPONSORED_MODEL_UPSTREAM_MODEL: str = ""
    SPONSORED_DAILY_USER_LIMIT: int = Field(default=5, gt=0, le=50)
    SPONSORED_DAILY_GLOBAL_LIMIT: int | None = Field(default=None, gt=0)
    SPONSORED_MAX_OUTPUT_TOKENS: int = Field(default=1024, gt=0)
    SPONSORED_REQUEST_LEASE_SECONDS: int = Field(default=600, gt=0)

    # Web search over FINKI and UKIM sites; off unless the key is set.
    EXA_API_KEY: SecretStr | None = None
    # `*.` entries allow every subdomain; plain ones only the site itself and `www.`.
    # Only the main UKIM site: the other faculties' rules would mislead FINKI students.
    WEB_SEARCH_DOMAINS: list[str] = ["finki.ukim.mk", "*.finki.ukim.mk", "ukim.edu.mk"]
    # Outdated copies of the old FINKI site.
    WEB_SEARCH_EXCLUDED_DOMAINS: list[str] = [
        "oldsite.finki.ukim.mk",
        "old.finki.ukim.mk",
        "skopje2web.finki.ukim.mk",
    ]
    # Each search is a paid Exa request; past this many in a UTC day the tool declines.
    WEB_SEARCH_DAILY_LIMIT: int = Field(default=200, gt=0)

    POSTHOG_KEY: str = ""
    POSTHOG_HOST: str = "https://eu.i.posthog.com"
    # The PostHog survey that shows feedback on LLM traces; off unless both are set.
    POSTHOG_FEEDBACK_SURVEY_ID: str = ""
    POSTHOG_FEEDBACK_QUESTION_ID: str = ""
    APP_REVISION: str = ""
    # Document source pin only; FAQ content is updated independently.
    RAG_SYNC_EXPECTED_SOURCE_COMMIT: str = ""

    CHAT_HISTORY_MAX_TURNS: int = 30

    ALLOWED_ORIGINS: list[str] = ["*"]
    EXPOSE_HEADERS: list[str] = ["*"]

    HOST: str = "0.0.0.0"  # noqa: S104
    PORT: int = 8880

    @model_validator(mode="after")
    def validate_database_pool_sizes(self) -> Self:
        if self.DATABASE_POOL_MIN_SIZE > self.DATABASE_POOL_MAX_SIZE:
            msg = "DATABASE_POOL_MIN_SIZE must be <= DATABASE_POOL_MAX_SIZE"
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def validate_mcp_server_names(self) -> Self:
        names = [server.name for server in self.MCP_SERVERS]
        if len(names) != len(set(names)):
            msg = "MCP_SERVERS entries must have unique names"
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def validate_sponsored_model_settings(self) -> Self:
        try:
            model = Model(self.SPONSORED_MODEL_ID)
        except ValueError:
            msg = "SPONSORED_MODEL_ID must be a fixed catalog chat model"
            raise ValueError(msg) from None
        if model not in CURATED_CHAT_MODELS:
            msg = "SPONSORED_MODEL_ID must be a fixed catalog chat model"
            raise ValueError(msg)
        if (
            is_opencode_go_base_url(self.SPONSORED_MODEL_BASE_URL)
            and self.SPONSORED_MODEL_PROVIDER != "openai"
        ):
            msg = "SPONSORED_MODEL_PROVIDER must be openai for the OpenCode Go endpoint"
            raise ValueError(msg)
        if not self.SPONSORED_MODEL_ENABLED:
            return self
        if (
            self.SPONSORED_MODEL_API_KEY is None
            or not self.SPONSORED_MODEL_API_KEY.get_secret_value().strip()
        ):
            msg = "SPONSORED_MODEL_API_KEY is required when SPONSORED_MODEL_ENABLED is true"
            raise ValueError(msg)
        if self.SPONSORED_DAILY_GLOBAL_LIMIT is None:
            msg = "SPONSORED_DAILY_GLOBAL_LIMIT is required when SPONSORED_MODEL_ENABLED is true"
            raise ValueError(msg)
        derived_provider = provider_for_model(model)
        if derived_provider == "ollama":
            msg = "SPONSORED_MODEL_PROVIDER=ollama is rejected"
            raise ValueError(msg)
        if derived_provider != self.SPONSORED_MODEL_PROVIDER:
            msg = "SPONSORED_MODEL_PROVIDER must match provider derived from SPONSORED_MODEL_ID"
            raise ValueError(msg)
        return self

    @field_validator("MCP_HTTP_URLS", "MCP_SSE_URLS", mode="before")
    @classmethod
    def parse_comma_separated(cls, v: object) -> str:
        """Normalise the value to a plain string — empty or comma-separated URLs."""
        return str(v).strip() if v else ""

    @field_validator("BYOK_ALLOWED_BASE_URLS", mode="before")
    @classmethod
    def parse_byok_base_urls(cls, v: object) -> str:
        """Normalise the BYOK custom endpoint allowlist to comma-separated URLs."""
        return str(v).strip() if v else ""

    @field_validator("SPONSORED_DAILY_GLOBAL_LIMIT", mode="before")
    @classmethod
    def parse_optional_sponsored_global_limit(
        cls,
        value: int | str | None,
    ) -> int | str | None:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("EXA_API_KEY", mode="before")
    @classmethod
    def parse_optional_exa_key(cls, v: object) -> object:
        """Compose passes a blank value when the key is unset; that means off."""
        return None if isinstance(v, str) and not v.strip() else v

    @field_validator("SPONSORED_MODEL_BASE_URL", mode="before")
    @classmethod
    def parse_sponsored_base_url(cls, v: str | None) -> str | None:
        if v is None or not v.strip():
            return None
        canonical = _canonical_sponsored_base_url(v)
        if canonical is None:
            msg = (
                "SPONSORED_MODEL_BASE_URL must be an HTTPS URL without credentials, "
                "query parameters, or fragments"
            )
            raise ValueError(msg)
        return canonical

    def insecure_secret_names(self) -> list[str]:
        insecure_names: list[str] = []
        if _is_insecure_secret(self.API_KEY, _API_KEY_DEFAULT):
            insecure_names.append("API_KEY")
        if _is_insecure_secret(
            self.CREDENTIAL_ENCRYPTION_KEY,
            _CREDENTIAL_ENCRYPTION_KEY_DEFAULT,
        ):
            insecure_names.append("CREDENTIAL_ENCRYPTION_KEY")
        if (self.MCP_HTTP_URLS or self.MCP_SSE_URLS) and _is_insecure_secret(
            self.MCP_API_KEY,
            _MCP_API_KEY_DEFAULT,
        ):
            insecure_names.append("MCP_API_KEY")
        if self.SPONSORED_MODEL_ENABLED and (
            self.SPONSORED_MODEL_API_KEY is None
            or not self.SPONSORED_MODEL_API_KEY.get_secret_value().strip()
        ):
            insecure_names.append("SPONSORED_MODEL_API_KEY")
        insecure_names.extend(
            f"MCP_SERVERS.{server.name}.api_key"
            for server in self.MCP_SERVERS
            if server.api_key
            and _is_insecure_secret(
                server.api_key,
                _MCP_API_KEY_DEFAULT,
            )
        )
        return insecure_names

    def mcp_http_url_list(self) -> list[str]:
        return [u for u in self.MCP_HTTP_URLS.split(",") if u]

    def mcp_sse_url_list(self) -> list[str]:
        return [u for u in self.MCP_SSE_URLS.split(",") if u]

    def byok_allowed_base_url_list(self) -> list[str]:
        urls: list[str] = []
        for url in self.BYOK_ALLOWED_BASE_URLS.split(","):
            canonical = _canonical_byok_base_url(url)
            if canonical is not None:
                urls.append(canonical)
        return urls

    def is_byok_base_url_allowed(self, value: str) -> bool:
        canonical = _canonical_byok_base_url(value)
        return canonical is not None and canonical in self.byok_allowed_base_url_list()

    def mcp_server_configs(self) -> list[McpServerSettings]:
        if self.MCP_SERVERS:
            return self.MCP_SERVERS

        return [
            *[
                McpServerSettings(
                    name=url,
                    url=url,
                    transport="streamable_http",
                    api_key=self.MCP_API_KEY,
                )
                for url in self.mcp_http_url_list()
            ],
            *[
                McpServerSettings(
                    name=url,
                    url=url,
                    transport="sse",
                    api_key=self.MCP_API_KEY,
                )
                for url in self.mcp_sse_url_list()
            ],
        ]
