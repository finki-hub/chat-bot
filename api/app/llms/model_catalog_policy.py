from dataclasses import dataclass
from typing import Final

from app.llms.model_catalog_types import CatalogProvider, ExecutionPolicy
from app.llms.models import (
    ANTHROPIC_NO_SAMPLING_MODELS,
    CHAT_MODEL_ORDER,
    CHAT_MODELS,
    OPENAI_NO_SAMPLING_MODELS,
    OPENCODE_GO_NO_SAMPLING_MODELS,
    REASONING_CAPABLE_MODELS,
    Model,
)


@dataclass(frozen=True, slots=True)
class CatalogPolicy:
    model: Model
    provider: CatalogProvider
    display_name: str
    execution: ExecutionPolicy


def _policy(
    model: Model,
    provider: CatalogProvider,
    display_name: str,
) -> CatalogPolicy:
    return CatalogPolicy(
        model=model,
        provider=provider,
        display_name=display_name,
        execution=ExecutionPolicy(
            reasoning=model in REASONING_CAPABLE_MODELS,
            sampling=model
            not in (
                ANTHROPIC_NO_SAMPLING_MODELS
                | OPENAI_NO_SAMPLING_MODELS
                | OPENCODE_GO_NO_SAMPLING_MODELS
            ),
            tool_call=provider != "ollama",
            structured_output=provider != "ollama",
        ),
    )


MODEL_CATALOG: Final[tuple[CatalogPolicy, ...]] = (
    _policy(Model.GPT_6_3_ASTRA, "openai", "GPT-6.3 Astra"),
    _policy(Model.GPT_6_2_SOL, "openai", "GPT-6.2 Sol"),
    _policy(Model.GPT_6_1_TERRA, "openai", "GPT-6.1 Terra"),
    _policy(Model.GPT_6_LUNA, "openai", "GPT-6 Luna"),
    _policy(Model.GPT_5_4_MINI, "openai", "GPT-5.4 Mini"),
    _policy(Model.GEMINI_HELIUM, "google", "Gemini Helium"),
    _policy(
        Model.GEMINI_4_NEON,
        "google",
        "Gemini 4 Neon",
    ),
    _policy(
        Model.GEMINI_3_5_FLASH_LITE,
        "google",
        "Gemini 3.5 Flash Lite",
    ),
    _policy(Model.CLAUDE_FABLE_5_2, "anthropic", "Claude Fable 5.2"),
    _policy(Model.CLAUDE_OPUS_5_6, "anthropic", "Claude Opus 5.6"),
    _policy(Model.CLAUDE_SONNET_5_6, "anthropic", "Claude Sonnet 5.6"),
    _policy(Model.CLAUDE_HAIKU_5_5, "anthropic", "Claude Haiku 5.5"),
    _policy(
        Model.OPENROUTER_DEEPSEEK_V4_1_FLASH_1214,
        "openrouter",
        "DeepSeek V4.1 Flash 1214",
    ),
    _policy(
        Model.OPENROUTER_DEEPSEEK_V4_PRO_0813,
        "openrouter",
        "DeepSeek V4 Pro 0813",
    ),
    _policy(Model.OPENROUTER_GLM_5_4, "openrouter", "GLM-5.4"),
    _policy(Model.OPENROUTER_KIMI_K3_1_PRO, "openrouter", "Kimi K3.1 Pro"),
    _policy(
        Model.OPENROUTER_QWEN4_MAX,
        "openrouter",
        "Qwen4 Max",
    ),
    _policy(Model.OPENROUTER_QWEN4_35B, "openrouter", "Qwen4 35B"),
    _policy(Model.OPENROUTER_MINIMAX_M4, "openrouter", "MiniMax M4"),
    _policy(Model.OPENROUTER_GROK_4_7, "openrouter", "Grok 4.7"),
    _policy(Model.OPENCODE_GO_GPT_6_LUNA, "opencode-go", "GPT-6 Luna"),
    _policy(Model.OPENCODE_GO_GROK_4_7, "opencode-go", "Grok 4.7"),
    _policy(Model.OPENCODE_GO_CLAUDE_HAIKU_5_5, "opencode-go", "Claude Haiku 5.5"),
    _policy(Model.OPENCODE_GO_MINIMAX_M4, "opencode-go", "MiniMax M4"),
    _policy(Model.OPENCODE_GO_QWEN4_MAX, "opencode-go", "Qwen4 Max"),
    _policy(Model.OPENCODE_GO_GLM_5_4, "opencode-go", "GLM-5.4"),
    _policy(Model.OPENCODE_GO_KIMI_K3_1_PRO, "opencode-go", "Kimi K3.1 Pro"),
    _policy(
        Model.OPENCODE_GO_DEEPSEEK_V4_1_FLASH, "opencode-go", "DeepSeek V4.1 Flash"
    ),
    _policy(Model.OPENCODE_GO_DEEPSEEK_V4_PRO, "opencode-go", "DeepSeek V4 Pro"),
)

_CATALOG_MODELS = tuple(policy.model for policy in MODEL_CATALOG)
CURATED_CHAT_MODELS: Final[frozenset[Model]] = frozenset(_CATALOG_MODELS)
if len(_CATALOG_MODELS) != len(set(_CATALOG_MODELS)):
    msg = "Catalog policy must not contain duplicate models"
    raise RuntimeError(msg)
if not set(_CATALOG_MODELS).issubset(CHAT_MODELS):
    msg = "Catalog policy models must be a subset of executable chat models"
    raise RuntimeError(msg)

# Keep the executable models in the same order as the curated picker catalog.
if (
    tuple(model for model in CHAT_MODEL_ORDER if model in _CATALOG_MODELS)
    != _CATALOG_MODELS
):
    msg = "Catalog policy order must preserve executable chat model order"
    raise RuntimeError(msg)
