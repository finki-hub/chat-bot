"""Single source of truth for hosted-model token price estimates (USD per 1M tokens).

Update prices here when a provider changes them. Self-hosted local GPU models have no
marginal token cost and are priced at 0; provider models without a reliable published price
are omitted, so callers treat their cost as unknown rather than guessing. These static
estimates are diagnostics, not provider billing records.
"""

from app.llms.models import ChatModel, Model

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
    Model.OPENROUTER_DEEPSEEK_V4_1_FLASH_1214: (0.15, 0.60),
    Model.OPENROUTER_QWEN4_MAX: (1.425, 4.275),
}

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
) -> tuple[float, float, float] | None:
    """(input, output, total) USD for a generation, or None when the price is unknown.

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
    input_cost = input_tokens / 1_000_000 * price[0]
    output_cost = output_tokens / 1_000_000 * price[1]
    return (input_cost, output_cost, input_cost + output_cost)
