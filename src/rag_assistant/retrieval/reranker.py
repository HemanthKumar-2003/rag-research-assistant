from dataclasses import dataclass

from sentence_transformers import CrossEncoder

from rag_assistant.retrieval.models import (
    HybridSearchResult,
    RerankedSearchResult,
)


@dataclass(frozen=True, slots=True)
class RerankerConfig:
    """Configuration for the cross-encoder reranker."""

    model_name: str = "cross-encoder/ms-marco-MiniLM-L6-v2"

    batch_size: int = 16

    max_length: int = 512

    device: str | None = None

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError("batch_size must be greater than zero.")

        if self.max_length <= 0:
            raise ValueError("max_length must be greater than zero.")


class CrossEncoderReranker:
    """Rerank retrieved document chunks using a cross-encoder."""

    def __init__(
        self,
        config: RerankerConfig | None = None,
    ) -> None:
        self.config = config or RerankerConfig()

        self.model = CrossEncoder(
            self.config.model_name,
            max_length=self.config.max_length,
            device=self.config.device,
        )

    def score_pairs(
        self,
        query: str,
        passages: list[str],
    ) -> list[float]:
        """Score the relevance of each passage to the query."""

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if not passages:
            return []

        pairs = [(query, passage) for passage in passages]

        scores = self.model.predict(
            pairs,
            batch_size=self.config.batch_size,
            show_progress_bar=False,
        )

        return [float(score) for score in scores]

    def rerank(
        self,
        query: str,
        candidates: list[HybridSearchResult],
        top_k: int = 5,
    ) -> list[RerankedSearchResult]:
        """Rerank hybrid retrieval candidates."""

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if not candidates:
            return []

        passages = [candidate.chunk.text for candidate in candidates]

        scores = self.score_pairs(
            query=query,
            passages=passages,
        )

        scored_candidates = [
            (rank, candidate, score)
            for rank, (candidate, score) in enumerate(
                zip(
                    candidates,
                    scores,
                    strict=True,
                ),
                start=1,
            )
        ]

        scored_candidates.sort(
            key=lambda item: item[2],
            reverse=True,
        )

        return [
            RerankedSearchResult(
                hybrid_result=candidate,
                rerank_score=score,
                original_rank=original_rank,
                rerank_rank=new_rank,
            )
            for new_rank, (
                original_rank,
                candidate,
                score,
            ) in enumerate(
                scored_candidates[:top_k],
                start=1,
            )
        ]
