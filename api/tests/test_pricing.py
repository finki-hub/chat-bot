import pytest

from app.llms.models import Model
from app.llms.pricing import CACHED_INPUT_PRICING, HOSTED_PRICING, cost_usd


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


@pytest.mark.parametrize(
    "model",
    [Model.OPENROUTER_GROK_4_7, Model.OPENROUTER_DEEPSEEK_V4_1_FLASH_1214],
)
def test_models_without_reliable_prices_remain_unpriced(model: Model) -> None:
    assert model not in HOSTED_PRICING
    assert cost_usd(model, 1_000_000, 1_000_000) is None


def test_cached_input_is_charged_at_the_cache_price() -> None:
    costs = cost_usd(Model.GPT_6_LUNA, 1_000_000, 0, 900_000)

    assert costs is not None
    assert costs[0] == pytest.approx(0.1 * 0.10 + 0.9 * 0.01)


def test_every_priced_model_has_a_cheaper_cache_price() -> None:
    assert CACHED_INPUT_PRICING.keys() == HOSTED_PRICING.keys()
    assert all(
        CACHED_INPUT_PRICING[model] < price[0]
        for model, price in HOSTED_PRICING.items()
    )


def test_claude_cache_writes_cost_more_than_plain_input() -> None:
    costs = cost_usd(Model.CLAUDE_SONNET_5_6, 1_000_000, 0, 500_000, 400_000)

    # 100k plain, 400k written at 1.25x and 500k read from the cache.
    assert costs is not None
    assert costs[0] == pytest.approx(0.2 + 1.0 + 0.05)


def test_other_providers_have_no_cache_write_surcharge() -> None:
    assert cost_usd(Model.GPT_6_LUNA, 1_000_000, 0, 0, 1_000_000) == (0.1, 0.0, 0.1)
