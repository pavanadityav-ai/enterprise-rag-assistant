"""Step 2 of RAG: hybrid retrieval = keyword search (BM25) + semantic search (embeddings).

The two result lists are merged with Reciprocal Rank Fusion (RRF):
each chunk gets 1 / (60 + rank) from every list it appears in. Chunks ranked
high by BOTH methods win. RRF uses ranks, not raw scores, so we don't need to
worry that BM25 scores and cosine scores are on different scales.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from .bm25 import BM25
from .chunking import Chunk
from .vector_store import Embedder, VectorStore


def rank(scores) -> list[int]:
    """Chunk indexes sorted from best score to worst."""
    return list(np.argsort(-np.asarray(scores), kind="stable"))


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> list[int]:
    fused: dict[int, float] = {}
    for ranking in rankings:
        for position, idx in enumerate(ranking):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + position + 1)
    return sorted(fused, key=fused.get, reverse=True)


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], embed_queries: Embedder, embed_passages: Embedder):
        self.chunks = chunks
        self.embed_queries = embed_queries
        self.bm25 = BM25([c.text for c in chunks])
        self.store = VectorStore(embed_passages([c.text for c in chunks]))  # embed all chunks ONCE

    def search(self, query: str, top_k: int = 4, mode: str = "hybrid",
               allowed: Callable[[Chunk], bool] | None = None) -> list[Chunk]:
        """mode = "hybrid", "semantic" or "keyword" (useful for comparing them in evaluation).
        allowed = access-control filter: chunks the user may not read are removed
        BEFORE ranking, so they can never reach the LLM."""
        keyword_scores = self.bm25.scores(query)
        keyword_rank = rank(keyword_scores)
        # Only chunks that share a word with the query are real keyword matches. Without this,
        # a Telugu question (no English words in common) gave BM25 a random order that pulled
        # hybrid results down. Error analysis found this bug.
        keyword_matches = [i for i in keyword_rank if keyword_scores[i] > 0]
        semantic_rank = rank(self.store.scores(self.embed_queries([query])[0]))
        if mode == "keyword":
            order = keyword_rank
        elif mode == "semantic":
            order = semantic_rank
        else:
            order = reciprocal_rank_fusion([keyword_matches, semantic_rank]) if keyword_matches else semantic_rank
        if allowed is not None:
            order = [i for i in order if allowed(self.chunks[i])]
        return [self.chunks[i] for i in order[:top_k]]
