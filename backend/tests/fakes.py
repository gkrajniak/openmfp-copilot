from dataclasses import dataclass, field

from anthropic.types.beta import BetaToolUseBlock

from openmfp_copilot.documents.repository import ChunkMatch, SourceKey
from openmfp_copilot.libraries.models import Organization


def get_readme_call(organization: str, name: str, tool_use_id: str = "toolu_1") -> BetaToolUseBlock:
    return BetaToolUseBlock(
        id=tool_use_id,
        name="get_readme",
        input={"organization": organization, "name": name},
        type="tool_use",
    )


@dataclass
class FakeSearch:
    matches: list[ChunkMatch] = field(default_factory=list)
    error: Exception | None = None
    calls: list[tuple[str, int | None]] = field(default_factory=list)

    async def search(self, question: str, limit: int | None) -> list[ChunkMatch]:
        self.calls.append((question, limit))
        if self.error is not None:
            raise self.error
        return self.matches


def chunk_match(
    repository: str,
    heading: str,
    body: str,
    *,
    organization: Organization = Organization.OPENMFP,
    chunk_index: int = 0,
    distance: float = 0.3,
) -> ChunkMatch:
    return ChunkMatch(
        source=SourceKey(organization, repository, "README"),
        chunk_index=chunk_index,
        content=f"{organization}/{repository} > {heading}\n\n{body}",
        distance=distance,
    )
