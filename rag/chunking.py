"""Step 1 of RAG: load documents and split them into small chunks.

Why chunks? An LLM can only read a limited amount of text (its context window),
and we want to send it ONLY the parts that answer the question.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Chunk:
    id: str        # unique id, e.g. "leave_policy.md#2"
    text: str      # the chunk text (title + section heading + content)
    source: str    # file name, used for citations
    section: str   # section heading, used for citations
    meta: dict = field(default_factory=dict)


def load_documents(folder: str | Path) -> dict[str, str]:
    """Read every .md / .txt / .pdf file in a folder. Returns {file_name: text}."""
    docs = {}
    for path in sorted(Path(folder).iterdir()):
        if path.suffix.lower() in {".md", ".txt"}:
            docs[path.name] = path.read_text(encoding="utf-8")
        elif path.suffix.lower() == ".pdf":
            from pypdf import PdfReader  # only needed if you add PDFs
            reader = PdfReader(str(path))
            docs[path.name] = "\n".join(page.extract_text() or "" for page in reader.pages)
    return docs


def _split_long(text: str, max_chars: int, overlap: int) -> list[str]:
    """Split long text on sentence boundaries, keeping some overlap between pieces."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    pieces, current = [], ""
    for sentence in sentences:
        if current and len(current) + len(sentence) + 1 > max_chars:
            pieces.append(current.strip())
            current = current[-overlap:] if overlap else ""   # carry the end of the last piece forward
        current += " " + sentence
    if current.strip():
        pieces.append(current.strip())
    return pieces


def chunk_document(name: str, text: str, max_chars: int = 800, overlap: int = 100) -> list[Chunk]:
    """Split one document by its '## ' headings; split long sections further.

    Each chunk starts with the document title and section heading, so it still
    makes sense on its own when it is retrieved without the rest of the file.
    """
    title_match = re.search(r"^#\s+(.+)$", text, flags=re.MULTILINE)
    title = title_match.group(1).strip() if title_match else name
    sections = re.split(r"^##\s+", text, flags=re.MULTILINE)[1:]  # [0] is the title part
    if not sections:  # plain text without headings
        sections = ["General\n" + text]

    chunks = []
    for section in sections:
        heading, _, body = section.partition("\n")
        for piece in _split_long(body, max_chars, overlap):
            chunks.append(Chunk(
                id=f"{name}#{len(chunks)}",
                text=f"{title} — {heading.strip()}\n{piece}",
                source=name,
                section=heading.strip(),
            ))
    return chunks


def chunk_folder(folder: str | Path, **kwargs) -> list[Chunk]:
    all_chunks = []
    for name, text in load_documents(folder).items():
        all_chunks.extend(chunk_document(name, text, **kwargs))
    return all_chunks
