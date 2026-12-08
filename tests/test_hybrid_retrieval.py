from rag_assistant.chunking.models import (
    DocumentChunk,
)
from rag_assistant.embeddings.models import (
    SearchResult,
)
from rag_assistant.retrieval import (
    reciprocal_rank_fusion,
)


def make_chunk(
    chunk_id: str,
    chunk_index: int,
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        document_id="document-1",
        source_name="paper.pdf",
        page_number=1,
        chunk_index=chunk_index,
        text=f"Text for {chunk_id}",
    )


def test_rrf_rewards_results_from_both_lists() -> None:
    chunk_a = make_chunk("a", 0)
    chunk_b = make_chunk("b", 1)
    chunk_c = make_chunk("c", 2)

    dense_results = [
        SearchResult(
            chunk=chunk_a,
            score=0.90,
        ),
        SearchResult(
            chunk=chunk_b,
            score=0.80,
        ),
    ]

    sparse_results = [
        SearchResult(
            chunk=chunk_a,
            score=0.50,
        ),
        SearchResult(
            chunk=chunk_c,
            score=0.40,
        ),
    ]

    results = reciprocal_rank_fusion(
        dense_results=dense_results,
        sparse_results=sparse_results,
        top_k=3,
    )

    assert results[0].chunk.chunk_id == "a"

    assert results[0].dense_rank == 1
    assert results[0].sparse_rank == 1
