from dataclasses import dataclass

from openmfp_copilot.config import ClaudeModel


@dataclass(frozen=True)
class ModelInfo:
    id: ClaudeModel
    name: str
    input_usd_per_mtok: float
    output_usd_per_mtok: float
    cache_read_usd_per_mtok: float


MODEL_CATALOG: tuple[ModelInfo, ...] = (
    ModelInfo("claude-haiku-5-5", "Claude Haiku 5.5", 0.10, 0.50, 0.01),
    ModelInfo("claude-sonnet-5-5", "Claude Sonnet 5.5", 2.0, 10.0, 0.10),
    ModelInfo("claude-opus-5-5", "Claude Opus 5.5", 4.0, 20.0, 0.20),
    ModelInfo("claude-fable-5-2", "Claude Fable 5.2", 8.0, 40.0, 0.20),
)
