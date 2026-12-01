"""Semantic search: embeddings + a tiny in-memory vector store.

An embedding model turns text into a list of numbers (a vector). Texts with
similar meaning get vectors pointing in a similar direction, so we can search
by MEANING using cosine similarity. Vector databases like Chroma, FAISS or
Pinecone do exactly this, at larger scale.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

# An "embedder" is any function: list of texts -> 2D array (one vector per text)
Embedder = Callable[[list[str]], np.ndarray]


def make_e5_embedder(model_name: str = "intfloat/multilingual-e5-small") -> tuple[Embedder, Embedder]:
    """Load a free multilingual embedding model (understands Telugu + English).

    E5 models expect a "query: " prefix for questions and "passage: " for documents.
    Returns (embed_queries, embed_passages).
    """
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)

    def embed_queries(texts: list[str]) -> np.ndarray:
        return model.encode([f"query: {t}" for t in texts], normalize_embeddings=True)

    def embed_passages(texts: list[str]) -> np.ndarray:
        return model.encode([f"passage: {t}" for t in texts], normalize_embeddings=True, batch_size=32)

    return embed_queries, embed_passages


class VectorStore:
    def __init__(self, vectors: np.ndarray):
        vectors = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        self.vectors = vectors / np.clip(norms, 1e-12, None)   # normalise so dot product = cosine

    def scores(self, query_vector: np.ndarray) -> np.ndarray:
        q = np.asarray(query_vector, dtype=np.float32).ravel()
        q = q / max(np.linalg.norm(q), 1e-12)
        return self.vectors @ q                                   # cosine similarity with every chunk
