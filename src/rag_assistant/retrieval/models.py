from dataclasses import dataclass

from rag_assistant.chunking.models import DocumentChunk


@dataclass(frozen=True, slots=True)
class HybridSearchResult:
    """A search result produced by hybrid rank fusion."""

    chunk: DocumentChunk

    fused_score: float

    dense_rank: int | None
    sparse_rank: int | None

    dense_score: float | None
    sparse_score: float | None