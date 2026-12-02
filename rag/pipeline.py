"""The full RAG pipeline:
question -> security checks -> role-filtered hybrid retrieval -> grounded LLM answer -> audit log.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from .chunking import Chunk, chunk_folder
from .generator import BLOCKED, LLM, NOT_FOUND, build_messages, clean_answer, has_citation, make_groq_llm
from .retriever import HybridRetriever
from .security import AccessPolicy, AuditLog, is_prompt_injection, redact_pii
from .vector_store import Embedder, make_e5_embedder

ROOT = Path(__file__).resolve().parent.parent
DOCS_FOLDER = ROOT / "data" / "docs"
UNVERIFIED_NOTE = "\n\n(Note: this answer has no source citation, so please verify it with HR.)"


@dataclass
class Answer:
    question: str
    answer: str
    sources: list[Chunk]
    role: str = "employee"
    blocked: bool = False
    pii_removed: list[str] = field(default_factory=list)
    latency_s: float = 0.0

    def citations(self) -> list[str]:
        return [f"[{i}] {c.source} — {c.section}" for i, c in enumerate(self.sources, 1)]


class RAGPipeline:
    def __init__(self, llm: LLM, embed_queries: Embedder, embed_passages: Embedder,
                 docs_folder: str | Path = DOCS_FOLDER, top_k: int = 4,
                 policy: AccessPolicy | None = None, audit_log: AuditLog | None = None):
        self.llm = llm
        self.top_k = top_k
        self.policy = policy or AccessPolicy()
        self.audit = audit_log or AuditLog(None)
        self.chunks = chunk_folder(docs_folder)
        self.retriever = HybridRetriever(self.chunks, embed_queries, embed_passages)

    def ask(self, question: str, role: str = "employee") -> Answer:
        start = time.perf_counter()
        clean_question, pii = redact_pii(question)

        if is_prompt_injection(question):
            result = Answer(clean_question, BLOCKED, [], role, blocked=True, pii_removed=pii)
        else:
            sources = self.retriever.search(
                clean_question, top_k=self.top_k,
                allowed=lambda chunk: self.policy.can_read(role, chunk.source),
            )
            reply = clean_answer(self.llm(build_messages(clean_question, sources)))
            if NOT_FOUND not in reply and not has_citation(reply):
                reply += UNVERIFIED_NOTE          # never present an unsourced answer as fact
            result = Answer(clean_question, reply, sources, role, pii_removed=pii)

        result.latency_s = round(time.perf_counter() - start, 3)
        self.audit.record(role=role, question=clean_question, blocked=result.blocked,
                          pii_removed=pii, sources=[c.id for c in result.sources],
                          latency_s=result.latency_s)
        return result


def build_default_pipeline(api_key: str | None = None, audit_path: str | Path | None = ROOT / "logs" / "audit.jsonl") -> RAGPipeline:
    """Free setup: multilingual E5 embeddings (runs on CPU) + Groq LLM."""
    embed_queries, embed_passages = make_e5_embedder()
    return RAGPipeline(make_groq_llm(api_key=api_key), embed_queries, embed_passages,
                       audit_log=AuditLog(audit_path))
