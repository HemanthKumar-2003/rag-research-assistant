import pytest

from rag_assistant.retrieval import RetrievalConfig


def test_default_retrieval_config() -> None:

    config = RetrievalConfig()

    assert config.candidate_k == 30
    assert config.hybrid_k == 20
    assert config.final_k == 5


def test_final_k_must_be_positive() -> None:

    with pytest.raises(ValueError):
        RetrievalConfig(
            final_k=0,
        )


def test_hybrid_k_cannot_be_smaller_than_final_k() -> None:

    with pytest.raises(ValueError):
        RetrievalConfig(
            hybrid_k=3,
            final_k=5,
        )


def test_candidate_k_cannot_be_smaller_than_hybrid_k() -> None:

    with pytest.raises(ValueError):
        RetrievalConfig(
            candidate_k=5,
            hybrid_k=10,
        )
