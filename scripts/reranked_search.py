import argparse
from time import perf_counter

from rag_assistant.embeddings import TextEmbedder
from rag_assistant.retrieval import (
    CrossEncoderReranker,
    RetrievalConfig,
    RetrievalPipeline,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=("Run hybrid retrieval with cross-encoder reranking.")
    )

    parser.add_argument(
        "query",
        type=str,
    )

    parser.add_argument(
        "--candidate-k",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--hybrid-k",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
    )

    args = parser.parse_args()

    config = RetrievalConfig(
        candidate_k=args.candidate_k,
        hybrid_k=args.hybrid_k,
        final_k=args.top_k,
    )

    print("Loading embedding model...")

    embedder = TextEmbedder()

    print("Loading cross-encoder...")

    reranker = CrossEncoderReranker()

    pipeline = RetrievalPipeline(
        embedder=embedder,
        reranker=reranker,
        config=config,
    )

    print("Retrieving and reranking...")
    print()

    start_time = perf_counter()

    results = pipeline.retrieve(
        query=args.query,
    )

    elapsed_time = perf_counter() - start_time

    for result in results:
        print("=" * 80)

        print(f"Final rank: {result.rerank_rank}")

        print(f"Original hybrid rank: {result.original_rank}")

        print(f"Rerank score: {result.rerank_score:.4f}")

        print(f"RRF score: {result.hybrid_result.fused_score:.6f}")

        print(f"Dense rank: {result.hybrid_result.dense_rank}")

        print(f"Sparse rank: {result.hybrid_result.sparse_rank}")

        print(f"Source: {result.chunk.source_name}")

        print(f"Page: {result.chunk.page_number}")

        print(f"Chunk: {result.chunk.chunk_index}")

        print("-" * 80)

        print(result.chunk.text)

        print()

    print(f"Returned {len(results)} results.")

    print(f"Retrieval and reranking time: {elapsed_time:.3f} seconds")


if __name__ == "__main__":
    main()
