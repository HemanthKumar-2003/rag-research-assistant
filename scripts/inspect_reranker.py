from rag_assistant.retrieval import CrossEncoderReranker


def main() -> None:
    query = "What classification accuracy did the Vision Transformer achieve?"

    passages = [
        ("Vision Transformers use self-attention to process images."),
        ("The Vision Transformer achieved 97.3% classification accuracy."),
        ("The dataset contains four classes of MRI images."),
        ("London is the capital city of the United Kingdom."),
    ]

    print("Loading cross-encoder...")

    reranker = CrossEncoderReranker()

    print("Scoring passages...")
    print()

    scores = reranker.score_pairs(
        query=query,
        passages=passages,
    )

    results = sorted(
        zip(
            passages,
            scores,
            strict=True,
        ),
        key=lambda item: item[1],
        reverse=True,
    )

    print(f"Query: {query}")
    print()

    for rank, (passage, score) in enumerate(
        results,
        start=1,
    ):
        print("=" * 70)
        print(f"Rank: {rank}")
        print(f"Score: {score:.4f}")
        print(f"Passage: {passage}")
        print()


if __name__ == "__main__":
    main()
