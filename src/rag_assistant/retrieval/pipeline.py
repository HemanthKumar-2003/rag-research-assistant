from dataclasses import dataclass

from rag_assistant.embeddings import TextEmbedder
from rag_assistant.retrieval.hybrid import hybrid_search
from rag_assistant.retrieval.models import RerankedSearchResult
from rag_assistant.retrieval.reranker import CrossEncoderReranker


@dataclass(frozen=True, slots=True)
class RetrievalConfig:
    """Configuration for the complete retrieval pipeline."""

    candidate_k: int = 30

    hybrid_k: int = 20

    final_k: int = 5

    def __post_init__(self) -> None:
        if self.final_k <= 0:
            raise ValueError("final_k must be greater than zero.")

        if self.hybrid_k < self.final_k:
            raise ValueError("hybrid_k must be at least final_k.")

        if self.candidate_k < self.hybrid_k:
            raise ValueError("candidate_k must be at least hybrid_k.")


class RetrievalPipeline:
    """Coordinate hybrid retrieval and cross-encoder reranking."""

    def __init__(
        self,
        embedder: TextEmbedder,
        reranker: CrossEncoderReranker,
        config: RetrievalConfig | None = None,
    ) -> None:
        self.embedder = embedder

        self.reranker = reranker

        self.config = config or RetrievalConfig()

    def retrieve(
        self,
        query: str,
    ) -> list[RerankedSearchResult]:
        """Retrieve and rerank evidence for a user question."""

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        candidates = hybrid_search(
            query=query,
            embedder=self.embedder,
            top_k=self.config.hybrid_k,
            candidate_k=self.config.candidate_k,
        )

        return self.reranker.rerank(
            query=query,
            candidates=candidates,
            top_k=self.config.final_k,
        )
