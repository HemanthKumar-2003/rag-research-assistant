from dataclasses import dataclass

from rag_assistant.chunking.models import DocumentChunk
from rag_assistant.database import (
    search_chunks,
    search_chunks_fts,
)
from rag_assistant.embeddings import (
    SearchResult,
    TextEmbedder,
)
from rag_assistant.retrieval.models import (
    HybridSearchResult,
)


@dataclass(slots=True)
class _FusionState:
    chunk: DocumentChunk

    fused_score: float = 0.0

    dense_rank: int | None = None
    sparse_rank: int | None = None

    dense_score: float | None = None
    sparse_score: float | None = None

def reciprocal_rank_fusion(
    dense_results: list[SearchResult],
    sparse_results: list[SearchResult],
    top_k: int = 5,
    rrf_k: int = 60,
) -> list[HybridSearchResult]:
    """Combine dense and sparse rankings using RRF."""

    if top_k <= 0:
        raise ValueError(
            "top_k must be greater than zero."
        )

    if rrf_k <= 0:
        raise ValueError(
            "rrf_k must be greater than zero."
        )

    states: dict[str, _FusionState] = {}

    for rank, result in enumerate(
        dense_results,
        start=1,
    ):
        chunk_id = result.chunk.chunk_id

        state = states.setdefault(
            chunk_id,
            _FusionState(
                chunk=result.chunk
            ),
        )

        state.dense_rank = rank
        state.dense_score = result.score

        state.fused_score += (
            1.0 / (rrf_k + rank)
        )

    for rank, result in enumerate(
        sparse_results,
        start=1,
    ):
        chunk_id = result.chunk.chunk_id

        state = states.setdefault(
            chunk_id,
            _FusionState(
                chunk=result.chunk
            ),
        )

        state.sparse_rank = rank
        state.sparse_score = result.score

        state.fused_score += (
            1.0 / (rrf_k + rank)
        )

    ranked_states = sorted(
        states.values(),
        key=lambda state: state.fused_score,
        reverse=True,
    )

    return [
        HybridSearchResult(
            chunk=state.chunk,
            fused_score=state.fused_score,
            dense_rank=state.dense_rank,
            sparse_rank=state.sparse_rank,
            dense_score=state.dense_score,
            sparse_score=state.sparse_score,
        )
        for state in ranked_states[:top_k]
    ]

def hybrid_search(
    query: str,
    embedder: TextEmbedder,
    top_k: int = 5,
    candidate_k: int = 10,
) -> list[HybridSearchResult]:
    """Run dense and sparse retrieval and fuse the rankings."""

    if not query.strip():
        raise ValueError(
            "Query cannot be empty."
        )

    if candidate_k < top_k:
        raise ValueError(
            "candidate_k must be at least top_k."
        )

    query_embedding = embedder.embed_texts(
        [query]
    )[0]

    dense_results = search_chunks(
        query_embedding=query_embedding,
        top_k=candidate_k,
    )

    sparse_results = search_chunks_fts(
        query=query,
        top_k=candidate_k,
    )

    return reciprocal_rank_fusion(
        dense_results=dense_results,
        sparse_results=sparse_results,
        top_k=top_k,
    )