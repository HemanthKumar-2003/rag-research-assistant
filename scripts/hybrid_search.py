import argparse

from rag_assistant.embeddings import TextEmbedder
from rag_assistant.retrieval import hybrid_search


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run hybrid dense and sparse "
            "retrieval."
        )
    )

    parser.add_argument(
        "query",
        type=str,
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--candidate-k",
        type=int,
        default=10,
    )

    args = parser.parse_args()

    print("Loading embedding model...")

    embedder = TextEmbedder()

    print("Running hybrid search...")
    print()

    results = hybrid_search(
        query=args.query,
        embedder=embedder,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
    )

    for rank, result in enumerate(
        results,
        start=1,
    ):
        print("=" * 80)

        print(
            f"Hybrid rank: {rank} | "
            f"RRF score: "
            f"{result.fused_score:.6f}"
        )

        print(
            f"Dense rank: "
            f"{result.dense_rank} | "
            f"Dense score: "
            f"{result.dense_score}"
        )

        print(
            f"Sparse rank: "
            f"{result.sparse_rank} | "
            f"Sparse score: "
            f"{result.sparse_score}"
        )

        print(
            f"Source: "
            f"{result.chunk.source_name} | "
            f"Page: "
            f"{result.chunk.page_number} | "
            f"Chunk: "
            f"{result.chunk.chunk_index}"
        )

        print("-" * 80)

        print(result.chunk.text)

        print()


if __name__ == "__main__":
    main()