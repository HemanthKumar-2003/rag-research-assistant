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


@dataclass(frozen=True, slots=True)
class RerankedSearchResult:
    """A hybrid search result scored by a cross-encoder."""

    hybrid_result: HybridSearchResult
    rerank_score: float
    original_rank: int
    rerank_rank: int

    @property
    def chunk(self) -> DocumentChunk:
        """Return the original document chunk."""

        return self.hybrid_result.chunk
