import re
from enum import StrEnum
from typing import Final


class Model(StrEnum):
    BGE_M3 = "bge-m3:latest"

    GPT_6_3_ASTRA = "gpt-6.3-astra"
    GPT_6_2_SOL = "gpt-6.2-sol"
    GPT_6_1_TERRA = "gpt-6.1-terra"
    GPT_6_LUNA = "gpt-6-luna"
    GPT_5_4_MINI = "gpt-5.4-mini"
    TEXT_EMBEDDING_3_LARGE = "text-embedding-3-large"

    GEMINI_HELIUM = "gemini-helium"
    GEMINI_4_NEON = "gemini-4-neon"
    GEMINI_3_5_FLASH_LITE = "gemini-3.5-flash-lite"
    GEMINI_EMBEDDING_001 = "gemini-embedding-001"

    CLAUDE_FABLE_5_2 = "claude-fable-5-2"
    CLAUDE_OPUS_5_6 = "claude-opus-5-6"
    CLAUDE_SONNET_5_6 = "claude-sonnet-5-6"
    CLAUDE_HAIKU_5_5 = "claude-haiku-5-5"

    OPENROUTER_DEEPSEEK_V4_1_FLASH_1214 = "openrouter:deepseek/deepseek-v4.1-flash-1214"
    OPENROUTER_DEEPSEEK_V4_PRO_0813 = "openrouter:deepseek/deepseek-v4-pro-0813"
    OPENROUTER_GLM_5_4 = "openrouter:z-ai/glm-5.4"
    OPENROUTER_KIMI_K3_1_PRO = "openrouter:moonshotai/kimi-k3.1-pro"
    OPENROUTER_QWEN4_MAX = "openrouter:qwen/qwen4-max"
    OPENROUTER_QWEN4_35B = "openrouter:qwen/qwen4-35b-a3b"
    OPENROUTER_MINIMAX_M4 = "openrouter:minimax/minimax-m4"
    OPENROUTER_GROK_4_7 = "openrouter:x-ai/grok-4.7"

    OPENCODE_GO_GPT_6_LUNA = "opencode-go:gpt-6-luna"
    OPENCODE_GO_GROK_4_7 = "opencode-go:grok-4.7"
    OPENCODE_GO_CLAUDE_HAIKU_5_5 = "opencode-go:claude-haiku-5-5"
    OPENCODE_GO_MINIMAX_M4 = "opencode-go:minimax-m4"
    OPENCODE_GO_QWEN4_MAX = "opencode-go:qwen4-max"
    OPENCODE_GO_GLM_5_4 = "opencode-go:glm-5.4"
    OPENCODE_GO_KIMI_K3_1_PRO = "opencode-go:kimi-k3.1-pro"
    OPENCODE_GO_DEEPSEEK_V4_1_FLASH = "opencode-go:deepseek-v4.1-flash"
    OPENCODE_GO_DEEPSEEK_V4_PRO = "opencode-go:deepseek-v4-pro"

    QWEN3_30B_THINKING = "qwen3:30b-a3b-thinking-2507-q4_K_M"
    QWEN3_30B_INSTRUCT = "qwen3:30b-a3b-instruct-2507-q4_K_M"
    QWEN3_14B = "qwen3:14b-q4_K_M"

    MULTILINGUAL_E5_LARGE = "intfloat/multilingual-e5-large"
    BGE_M3_LOCAL = "BAAI/bge-m3"


MODEL_EMBEDDINGS_COLUMNS: Final[dict[Model, str]] = {
    Model.BGE_M3: "embedding_bge_m3",
    Model.BGE_M3_LOCAL: "embedding_bge_m3",
    Model.TEXT_EMBEDDING_3_LARGE: "embedding_text_embedding_3_large",
    Model.GEMINI_EMBEDDING_001: "embedding_gemini_embedding_001",
    Model.MULTILINGUAL_E5_LARGE: "embedding_multilingual_e5_large",
}

ACTIVE_EMBEDDING_MODELS: Final[frozenset[Model]] = frozenset(
    {
        Model.BGE_M3_LOCAL,
        Model.GEMINI_EMBEDDING_001,
        Model.TEXT_EMBEDDING_3_LARGE,
    },
)
ALL_MODELS_EMBEDDINGS: Final[tuple[Model, ...]] = (Model.BGE_M3_LOCAL,)
GPU_API_MODELS: Final[dict[Model, str]] = {Model.BGE_M3_LOCAL: "BAAI/bge-m3"}

CHAT_MODEL_ORDER: Final[tuple[Model, ...]] = (
    Model.GPT_6_3_ASTRA,
    Model.GPT_6_2_SOL,
    Model.GPT_6_1_TERRA,
    Model.GPT_6_LUNA,
    Model.GPT_5_4_MINI,
    Model.GEMINI_HELIUM,
    Model.GEMINI_4_NEON,
    Model.GEMINI_3_5_FLASH_LITE,
    Model.CLAUDE_FABLE_5_2,
    Model.CLAUDE_OPUS_5_6,
    Model.CLAUDE_SONNET_5_6,
    Model.CLAUDE_HAIKU_5_5,
    Model.OPENROUTER_DEEPSEEK_V4_1_FLASH_1214,
    Model.OPENROUTER_DEEPSEEK_V4_PRO_0813,
    Model.OPENROUTER_GLM_5_4,
    Model.OPENROUTER_KIMI_K3_1_PRO,
    Model.OPENROUTER_QWEN4_MAX,
    Model.OPENROUTER_QWEN4_35B,
    Model.OPENROUTER_MINIMAX_M4,
    Model.OPENROUTER_GROK_4_7,
    Model.OPENCODE_GO_GPT_6_LUNA,
    Model.OPENCODE_GO_GROK_4_7,
    Model.OPENCODE_GO_CLAUDE_HAIKU_5_5,
    Model.OPENCODE_GO_MINIMAX_M4,
    Model.OPENCODE_GO_QWEN4_MAX,
    Model.OPENCODE_GO_GLM_5_4,
    Model.OPENCODE_GO_KIMI_K3_1_PRO,
    Model.OPENCODE_GO_DEEPSEEK_V4_1_FLASH,
    Model.OPENCODE_GO_DEEPSEEK_V4_PRO,
)
CHAT_MODELS: Final[frozenset[Model]] = frozenset(CHAT_MODEL_ORDER)
type ChatModel = Model | str

_OLLAMA_MODEL_TAG_PATTERN: Final = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9._/-]*:[A-Za-z0-9][A-Za-z0-9._-]*",
)
_ACTIVE_CHAT_MODEL_ERROR: Final = "model must be an active chat model"

OPENAI_QUERY_TRANSFORM_MODELS: Final[frozenset[Model]] = frozenset(
    {
        Model.GPT_6_3_ASTRA,
        Model.GPT_6_2_SOL,
        Model.GPT_6_1_TERRA,
        Model.GPT_6_LUNA,
        Model.GPT_5_4_MINI,
    },
)
GOOGLE_QUERY_TRANSFORM_MODELS: Final[frozenset[Model]] = frozenset(
    {
        Model.GEMINI_HELIUM,
        Model.GEMINI_4_NEON,
        Model.GEMINI_3_5_FLASH_LITE,
    },
)
ANTHROPIC_QUERY_TRANSFORM_MODELS: Final[frozenset[Model]] = frozenset(
    {
        Model.CLAUDE_FABLE_5_2,
        Model.CLAUDE_OPUS_5_6,
        Model.CLAUDE_SONNET_5_6,
        Model.CLAUDE_HAIKU_5_5,
    },
)
OPENROUTER_QUERY_TRANSFORM_MODELS: Final[frozenset[Model]] = frozenset(
    {
        Model.OPENROUTER_DEEPSEEK_V4_1_FLASH_1214,
        Model.OPENROUTER_DEEPSEEK_V4_PRO_0813,
        Model.OPENROUTER_GLM_5_4,
        Model.OPENROUTER_KIMI_K3_1_PRO,
        Model.OPENROUTER_QWEN4_MAX,
        Model.OPENROUTER_QWEN4_35B,
        Model.OPENROUTER_MINIMAX_M4,
        Model.OPENROUTER_GROK_4_7,
    },
)
OPENROUTER_MANDATORY_REASONING_MODELS: Final[frozenset[Model]] = frozenset(
    {
        Model.OPENROUTER_GLM_5_4,
        Model.OPENROUTER_MINIMAX_M4,
        Model.OPENROUTER_GROK_4_7,
    },
)
OLLAMA_QUERY_TRANSFORM_MODELS: Final[frozenset[Model]] = frozenset()
OPENCODE_GO_QUERY_TRANSFORM_MODELS: Final[frozenset[Model]] = frozenset(
    model for model in CHAT_MODEL_ORDER if model.value.startswith("opencode-go:")
)
OPENCODE_GO_NO_SAMPLING_MODELS: Final[frozenset[Model]] = frozenset(
    {
        Model.OPENCODE_GO_GPT_6_LUNA,
        Model.OPENCODE_GO_CLAUDE_HAIKU_5_5,
        Model.OPENCODE_GO_KIMI_K3_1_PRO,
        Model.OPENCODE_GO_MINIMAX_M4,
    }
)
OPENCODE_GO_MANDATORY_REASONING_MODELS: Final[frozenset[Model]] = frozenset(
    {
        Model.OPENCODE_GO_GROK_4_7,
        Model.OPENCODE_GO_GLM_5_4,
        Model.OPENCODE_GO_KIMI_K3_1_PRO,
        Model.OPENCODE_GO_MINIMAX_M4,
    },
)
QUERY_TRANSFORM_MODELS: Final[frozenset[Model]] = frozenset(
    {
        *OPENAI_QUERY_TRANSFORM_MODELS,
        *GOOGLE_QUERY_TRANSFORM_MODELS,
        *ANTHROPIC_QUERY_TRANSFORM_MODELS,
        *OPENROUTER_QUERY_TRANSFORM_MODELS,
        *OPENCODE_GO_QUERY_TRANSFORM_MODELS,
        *OLLAMA_QUERY_TRANSFORM_MODELS,
    },
)

REASONING_CAPABLE_MODELS: Final[frozenset[Model]] = frozenset(
    {
        Model.GPT_6_3_ASTRA,
        Model.GPT_6_2_SOL,
        Model.GPT_6_1_TERRA,
        Model.GPT_6_LUNA,
        Model.GPT_5_4_MINI,
        Model.GEMINI_HELIUM,
        Model.GEMINI_4_NEON,
        Model.GEMINI_3_5_FLASH_LITE,
        Model.CLAUDE_FABLE_5_2,
        Model.CLAUDE_OPUS_5_6,
        Model.CLAUDE_SONNET_5_6,
        Model.CLAUDE_HAIKU_5_5,
        *OPENROUTER_QUERY_TRANSFORM_MODELS,
        *OPENCODE_GO_QUERY_TRANSFORM_MODELS,
    },
)
OPENAI_NO_SAMPLING_MODELS: Final[frozenset[Model]] = frozenset(
    {
        Model.GPT_6_3_ASTRA,
        Model.GPT_6_2_SOL,
        Model.GPT_6_1_TERRA,
        Model.GPT_6_LUNA,
        Model.GPT_5_4_MINI,
    },
)
ANTHROPIC_MANDATORY_REASONING_MODELS: Final[frozenset[Model]] = frozenset(
    {Model.CLAUDE_FABLE_5_2, Model.CLAUDE_OPUS_5_6},
)
ANTHROPIC_NO_SAMPLING_MODELS: Final[frozenset[Model]] = frozenset(
    {
        Model.CLAUDE_FABLE_5_2,
        Model.CLAUDE_OPUS_5_6,
        Model.CLAUDE_SONNET_5_6,
        Model.CLAUDE_HAIKU_5_5,
    },
)

HALFVEC_EMBEDDING_MODELS: Final[frozenset[Model]] = frozenset(
    {Model.TEXT_EMBEDDING_3_LARGE, Model.GEMINI_EMBEDDING_001},
)
MODEL_DISTANCE_THRESHOLDS: Final[dict[Model, float]] = dict.fromkeys(
    MODEL_EMBEDDINGS_COLUMNS,
    0.5,
)
MODEL_EMBEDDING_DIMENSIONS: Final[dict[Model, int]] = {
    Model.BGE_M3: 1024,
    Model.BGE_M3_LOCAL: 1024,
    Model.TEXT_EMBEDDING_3_LARGE: 3072,
    Model.GEMINI_EMBEDDING_001: 3072,
    Model.MULTILINGUAL_E5_LARGE: 1024,
}
BGE_M3_EMBEDDING_SPEC_VERSION: Final = "bge-m3-v1"
BGE_M3_LIFECYCLE_MODELS: Final[frozenset[Model]] = frozenset(
    {Model.BGE_M3, Model.BGE_M3_LOCAL},
)


def _validate_model_maps() -> None:
    columns = set(MODEL_EMBEDDINGS_COLUMNS)
    for mapping in (
        HALFVEC_EMBEDDING_MODELS,
        frozenset(MODEL_DISTANCE_THRESHOLDS),
        frozenset(MODEL_EMBEDDING_DIMENSIONS),
    ):
        unknown = set(mapping) - columns
        if unknown:
            names = ", ".join(sorted(model.value for model in unknown))
            msg = f"Embedding configuration references models without columns: {names}"
            raise RuntimeError(msg)


_validate_model_maps()


def model_id(model: ChatModel) -> str:
    return model.value if isinstance(model, Model) else model


def is_bge_m3_lifecycle_model(model: Model) -> bool:
    """Return whether a model uses the versioned BGE-M3 corpus lifecycle."""
    return model in BGE_M3_LIFECYCLE_MODELS


def is_ollama_model_tag(value: str) -> bool:
    return (
        not value.startswith(("openrouter:", "opencode-go:"))
        and _OLLAMA_MODEL_TAG_PATTERN.fullmatch(value) is not None
    )


def parse_chat_model(value: Model | str, active_models: frozenset[Model]) -> ChatModel:
    if isinstance(value, Model):
        if value in active_models:
            return value
        raise ValueError(_ACTIVE_CHAT_MODEL_ERROR)
    try:
        model = Model(value)
    except ValueError:
        if is_ollama_model_tag(value):
            return value
        raise ValueError(_ACTIVE_CHAT_MODEL_ERROR) from None
    if model in active_models:
        return model
    if is_ollama_model_tag(value):
        return value
    raise ValueError(_ACTIVE_CHAT_MODEL_ERROR)
