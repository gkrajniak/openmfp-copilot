from collections.abc import Mapping

from openmfp_copilot.agent.catalog import MODEL_CATALOG, ModelInfo
from openmfp_copilot.config import PromptCacheTtl

CACHE_WRITE_MULTIPLIER: dict[PromptCacheTtl, float] = {"5m": 1.25, "1h": 2.0}
TOKENS_PER_MTOK = 1_000_000


def model_info(model: str) -> ModelInfo:
    for info in MODEL_CATALOG:
        if info.id == model:
            return info
    raise ValueError(f"No prices for model {model}")


def usage_cost_usd(model: str, usage: Mapping[str, int], cache_ttl: PromptCacheTtl) -> float:
    info = model_info(model)
    write_price = info.input_usd_per_mtok * CACHE_WRITE_MULTIPLIER[cache_ttl]
    dollars = (
        usage.get("input_tokens", 0) * info.input_usd_per_mtok
        + usage.get("output_tokens", 0) * info.output_usd_per_mtok
        + usage.get("cache_read_input_tokens", 0) * info.cache_read_usd_per_mtok
        + usage.get("cache_creation_input_tokens", 0) * write_price
    )
    return dollars / TOKENS_PER_MTOK
