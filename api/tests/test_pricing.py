import pytest

from app.llms.models import Model
from app.llms.pricing import HOSTED_PRICING, cost_usd


@pytest.mark.parametrize(
    ("model", "expected_price"),
    [
        (Model.GPT_6_3_ASTRA, (8.00, 40.00)),
        (Model.GPT_6_2_SOL, (2.00, 10.00)),
        (Model.GPT_6_1_TERRA, (1.00, 5.00)),
        (Model.GPT_6_LUNA, (0.10, 0.50)),
        (Model.CLAUDE_HAIKU_5_5, (0.10, 0.50)),
        (Model.GEMINI_HELIUM, (1.50, 7.50)),
        (Model.GEMINI_4_NEON, (3.00, 15.00)),
        (Model.CLAUDE_FABLE_5_2, (8.00, 40.00)),
        (Model.OPENROUTER_DEEPSEEK_V4_1_FLASH_1214, (0.15, 0.60)),
        (Model.OPENROUTER_QWEN4_MAX, (1.425, 4.275)),
    ],
)
def test_new_curated_models_have_static_token_price_estimates(
    model: Model,
    expected_price: tuple[float, float],
) -> None:
    assert HOSTED_PRICING[model] == expected_price
    assert cost_usd(model, 1_000_000, 1_000_000) == (
        expected_price[0],
        expected_price[1],
        sum(expected_price),
    )


def test_replacement_models_without_verified_prices_remain_unpriced() -> None:
    assert Model.OPENROUTER_GROK_4_7 not in HOSTED_PRICING
    assert cost_usd(Model.OPENROUTER_GROK_4_7, 1_000_000, 1_000_000) is None
