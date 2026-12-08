from unittest.mock import patch

import pytest

from rag_assistant.chunking.models import DocumentChunk
from rag_assistant.retrieval import (
    CrossEncoderReranker,
    HybridSearchResult,
    RerankerConfig,
)


def make_candidate(
    chunk_id: str,
    chunk_index: int,
    text: str,
) -> HybridSearchResult:

    chunk = DocumentChunk(
        chunk_id=chunk_id,
        document_id="test-document",
        source_name="test.pdf",
        page_number=1,
        chunk_index=chunk_index,
        text=text,
    )

    return HybridSearchResult(
        chunk=chunk,
        fused_score=0.03,
        dense_rank=chunk_index + 1,
        sparse_rank=None,
        dense_score=0.75,
        sparse_score=None,
    )


@patch("rag_assistant.retrieval.reranker.CrossEncoder")
def test_reranker_reorders_candidates(
    mock_cross_encoder,
) -> None:

    mock_model = mock_cross_encoder.return_value

    mock_model.predict.return_value = [
        0.2,
        0.9,
        0.4,
    ]

    reranker = CrossEncoderReranker()

    candidates = [
        make_candidate("a", 0, "Passage A"),
        make_candidate("b", 1, "Passage B"),
        make_candidate("c", 2, "Passage C"),
    ]

    results = reranker.rerank(
        query="Test question",
        candidates=candidates,
        top_k=3,
    )

    assert results[0].chunk.chunk_id == "b"
    assert results[0].original_rank == 2
    assert results[0].rerank_rank == 1
    assert results[0].rerank_score == pytest.approx(0.9)

    assert results[1].chunk.chunk_id == "c"
    assert results[2].chunk.chunk_id == "a"


@patch("rag_assistant.retrieval.reranker.CrossEncoder")
def test_reranker_respects_top_k(
    mock_cross_encoder,
) -> None:

    mock_cross_encoder.return_value.predict.return_value = [
        0.1,
        0.7,
        0.5,
    ]

    reranker = CrossEncoderReranker()

    candidates = [
        make_candidate("a", 0, "Passage A"),
        make_candidate("b", 1, "Passage B"),
        make_candidate("c", 2, "Passage C"),
    ]

    results = reranker.rerank(
        query="Test question",
        candidates=candidates,
        top_k=2,
    )

    assert len(results) == 2


@patch("rag_assistant.retrieval.reranker.CrossEncoder")
def test_reranker_handles_empty_candidates(
    mock_cross_encoder,
) -> None:

    reranker = CrossEncoderReranker()

    results = reranker.rerank(
        query="Test question",
        candidates=[],
    )

    assert results == []

    mock_cross_encoder.return_value.predict.assert_not_called()


@patch("rag_assistant.retrieval.reranker.CrossEncoder")
def test_reranker_rejects_empty_query(
    mock_cross_encoder,
) -> None:

    reranker = CrossEncoderReranker()

    with pytest.raises(
        ValueError,
        match="Query cannot be empty",
    ):
        reranker.rerank(
            query=" ",
            candidates=[],
        )


def test_invalid_batch_size_is_rejected() -> None:

    with pytest.raises(ValueError):
        RerankerConfig(
            batch_size=0,
        )
