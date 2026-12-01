"""Keyword search with BM25 — the classic search-engine ranking formula.

Embeddings find chunks with similar MEANING. BM25 finds chunks with the same
WORDS (great for exact terms like "MFA", "PF", "₹4,000"). Using both = hybrid search.
"""
from __future__ import annotations

import math
import re
from collections import Counter

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "be", "to", "of", "and", "or", "in", "on",
    "for", "with", "by", "at", "from", "can", "i", "my", "me", "do", "does", "how",
    "what", "when", "where", "who", "which", "much", "many", "it", "this", "that", "per",
}


def tokenize(text: str) -> list[str]:
    """Lower-case words (Telugu letters included), without common filler words."""
    words = re.findall(r"[\wఀ-౿]+", text.lower())
    return [w for w in words if w not in STOPWORDS]


class BM25:
    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b                          # standard BM25 settings
        self.docs = [tokenize(d) for d in documents]
        self.doc_len = [len(d) for d in self.docs]
        self.avg_len = sum(self.doc_len) / max(len(self.docs), 1)
        self.term_freqs = [Counter(d) for d in self.docs]
        n = len(self.docs)
        doc_freq = Counter(word for d in self.docs for word in set(d))
        # IDF: rare words (in few chunks) get a higher weight than common words
        self.idf = {w: math.log(1 + (n - df + 0.5) / (df + 0.5)) for w, df in doc_freq.items()}

    def scores(self, query: str) -> list[float]:
        query_words = tokenize(query)
        results = []
        for tf, length in zip(self.term_freqs, self.doc_len):
            score = 0.0
            for w in query_words:
                if w in tf:
                    freq = tf[w]
                    norm = freq * (self.k1 + 1) / (freq + self.k1 * (1 - self.b + self.b * length / self.avg_len))
                    score += self.idf[w] * norm
            results.append(score)
        return results
