"""Single source of truth for hosted-model token price estimates (USD per 1M tokens).

Update prices here when a provider changes them. Self-hosted local GPU models have no
marginal token cost and are priced at 0; provider models without a reliable published price
are omitted, so callers treat their cost as unknown rather than guessing. These static
estimates are diagnostics, not provider billing records.
"""

from app.llms.models import ANTHROPIC_NO_SAMPLING_MODELS, ChatModel, Model

# (input_usd_per_1m, output_usd_per_1m) for hosted models with published standard rates.
HOSTED_PRICING: dict[Model, tuple[float, float]] = {
    Model.GPT_6_3_ASTRA: (8.00, 40.00),
    Model.GPT_6_2_SOL: (2.00, 10.00),
    Model.GPT_6_1_TERRA: (1.00, 5.00),
    Model.GPT_6_LUNA: (0.10, 0.50),
    Model.GPT_5_4_MINI: (0.75, 4.50),
    Model.GEMINI_HELIUM: (1.50, 7.50),
    Model.GEMINI_4_NEON: (3.00, 15.00),
    Model.GEMINI_3_5_FLASH_LITE: (0.30, 2.50),
    Model.CLAUDE_FABLE_5_2: (8.00, 40.00),
    Model.CLAUDE_OPUS_5_6: (4.00, 20.00),
    Model.CLAUDE_SONNET_5_6: (2.00, 10.00),
    Model.CLAUDE_HAIKU_5_5: (0.10, 0.50),
    Model.OPENROUTER_QWEN4_MAX: (1.425, 4.275),
}

# USD per 1M input tokens read from the provider's prompt cache.
CACHED_INPUT_PRICING: dict[Model, float] = {
    Model.GPT_6_3_ASTRA: 0.40,
    Model.GPT_6_2_SOL: 0.10,
    Model.GPT_6_1_TERRA: 0.05,
    Model.GPT_6_LUNA: 0.01,
    Model.GPT_5_4_MINI: 0.075,
    Model.GEMINI_HELIUM: 0.075,
    Model.GEMINI_4_NEON: 0.15,
    Model.GEMINI_3_5_FLASH_LITE: 0.03,
    Model.CLAUDE_FABLE_5_2: 0.20,
    Model.CLAUDE_OPUS_5_6: 0.20,
    Model.CLAUDE_SONNET_5_6: 0.10,
    Model.CLAUDE_HAIKU_5_5: 0.01,
    Model.OPENROUTER_QWEN4_MAX: 0.07125,
}

# Claude charges tokens written to its prompt cache above the normal input price.
_CLAUDE_CACHE_WRITE_MULTIPLIER = 1.25

# Models we run ourselves on the local GPU: zero marginal token cost.
SELF_HOSTED_MODELS: frozenset[Model] = frozenset(
    {
        Model.BGE_M3_LOCAL,
    },
)


def is_self_hosted(model: ChatModel) -> bool:
    if not isinstance(model, Model):
        return False
    return model in SELF_HOSTED_MODELS


def cost_usd(
    model: ChatModel,
    input_tokens: int,
    output_tokens: int,
    cached_input_tokens: int = 0,
    cache_write_tokens: int = 0,
) -> tuple[float, float, float] | None:
    """(input, output, total) USD for a generation, or None when the price is unknown.

    ``cached_input_tokens`` is the part of ``input_tokens`` read from the prompt cache;
    ``cache_write_tokens`` is the part written to it.

    Self-hosted models cost 0; an unpriced hosted model returns None so the caller can flag
    the cost as unknown instead of recording a fabricated 0.
    """
    if not isinstance(model, Model):
        return None
    if model in SELF_HOSTED_MODELS:
        return (0.0, 0.0, 0.0)
    price = HOSTED_PRICING.get(model)
    if price is None:
        return None
    cached = min(cached_input_tokens, input_tokens)
    cached_price = CACHED_INPUT_PRICING.get(model, price[0])
    input_cost = (
        (input_tokens - cached) * price[0] + cached * cached_price
    ) / 1_000_000
    if model in ANTHROPIC_NO_SAMPLING_MODELS:
        written = min(cache_write_tokens, input_tokens - cached)
        extra = price[0] * (_CLAUDE_CACHE_WRITE_MULTIPLIER - 1)
        input_cost += written * extra / 1_000_000
    output_cost = output_tokens / 1_000_000 * price[1]
    return (input_cost, output_cost, input_cost + output_cost)
