import pytest

from openmfp_copilot.evals.cost import usage_cost_usd


def test_usage_cost_prices_each_token_kind_at_the_model_rate() -> None:
    usage = {
        "input_tokens": 1_000_000,
        "output_tokens": 1_000_000,
        "cache_read_input_tokens": 1_000_000,
        "cache_creation_input_tokens": 1_000_000,
    }

    assert usage_cost_usd("claude-haiku-5-5", usage, "5m") == pytest.approx(
        0.10 + 0.50 + 0.01 + 0.125
    )
    assert usage_cost_usd("claude-sonnet-5-5", usage, "1h") == pytest.approx(
        2.0 + 10.0 + 0.10 + 4.0
    )


def test_usage_cost_treats_missing_counts_as_zero() -> None:
    assert usage_cost_usd("claude-opus-5-5", {"output_tokens": 500_000}, "5m") == pytest.approx(
        10.0
    )


def test_usage_cost_rejects_a_model_without_prices() -> None:
    with pytest.raises(ValueError, match="claude-unknown"):
        usage_cost_usd("claude-unknown", {}, "5m")
