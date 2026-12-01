"""The full RAG pipeline: question -> retrieve chunks -> LLM answer with citations."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .chunking import Chunk, chunk_folder
from .generator import LLM, build_messages, make_groq_llm
from .retriever import HybridRetriever
from .vector_store import Embedder, make_e5_embedder

DOCS_FOLDER = Path(__file__).resolve().parent.parent / "data" / "docs"


@dataclass
class Answer:
    question: str
    answer: str
    sources: list[Chunk]

    def citations(self) -> list[str]:
        return [f"[{i}] {c.source} — {c.section}" for i, c in enumerate(self.sources, 1)]


class RAGPipeline:
    def __init__(self, llm: LLM, embed_queries: Embedder, embed_passages: Embedder,
                 docs_folder: str | Path = DOCS_FOLDER, top_k: int = 4):
        self.llm = llm
        self.top_k = top_k
        self.chunks = chunk_folder(docs_folder)
        self.retriever = HybridRetriever(self.chunks, embed_queries, embed_passages)

    def ask(self, question: str) -> Answer:
        sources = self.retriever.search(question, top_k=self.top_k)
        reply = self.llm(build_messages(question, sources))
        return Answer(question, reply, sources)


def build_default_pipeline(api_key: str | None = None) -> RAGPipeline:
    """Free setup: multilingual E5 embeddings (runs on CPU) + Groq LLM."""
    embed_queries, embed_passages = make_e5_embedder()
    return RAGPipeline(make_groq_llm(api_key=api_key), embed_queries, embed_passages)
