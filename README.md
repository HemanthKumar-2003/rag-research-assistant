# AI Research & Technical Document Assistant

A production-style Retrieval-Augmented Generation (RAG) application
for querying research papers and technical documents.

## Project status

Currently under development.

## Planned features

- PDF document ingestion
- Text extraction and cleaning
- Intelligent chunking
- Embedding generation
- Vector search
- Hybrid retrieval
- Reranking
- LLM-based question answering
- Source citations
- RAG evaluation
- FastAPI backend
- Web interface
- Docker deployment
- Automated testing and CI/CD

## Retrieval Architecture

The application implements a multi-stage retrieval pipeline:

1. Dense semantic retrieval using Sentence Transformers.
2. PostgreSQL and pgvector for persistent vector storage.
3. HNSW indexing for approximate nearest-neighbour search.
4. PostgreSQL full-text search using a GIN index.
5. Reciprocal Rank Fusion for hybrid retrieval.
6. Cross-encoder reranking for candidate relevance scoring.

## Models

- Embeddings: all-MiniLM-L6-v2
- Reranking: ms-marco-MiniLM-L6-v2

## Retrieval Evaluation

Dense, hybrid and reranked retrieval are compared
using manually labelled evidence.

Formal retrieval metrics will be added in a later phase.