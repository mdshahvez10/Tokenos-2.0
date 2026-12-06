"""External sources for a chat: any PDF, text or Markdown file, split into retrievable chunks.

Chunks follow paragraph and sentence boundaries and never cross a page, so every passage
TokenOS puts in context can be cited by page.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field

CHUNK_CHARS = 900  # ~170 Luna tokens: small enough to retrieve precisely, large enough to keep context

_SENT = re.compile(r"(?<=[.!?])\s+")
_SPACE = re.compile(r"[ \t]+")


@dataclass(frozen=True)
class Chunk:
    chunk_id: int
    page: int
    text: str


@dataclass
class Document:
    name: str
    pages: int
    chunks: list[Chunk] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n\n".join(c.text for c in self.chunks)


def _clean(text: str) -> str:
    text = text.replace("\r", "\n")
    text = re.sub(r"-\n(?=[a-z])", "", text)  # words hyphenated across lines
    text = _SPACE.sub(" ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def chunk_pages(pages: list[str], max_chars: int = CHUNK_CHARS) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page_no, raw in enumerate(pages, start=1):
        text = _clean(raw)
        if not text:
            continue
        # Paragraphs, then sentences when a paragraph is longer than a chunk.
        units: list[str] = []
        for para in re.split(r"\n\s*\n", text):
            para = " ".join(para.split())
            if not para:
                continue
            if len(para) <= max_chars:
                units.append(para)
            else:
                units.extend(s for s in _SENT.split(para) if s)
        buf = ""
        for u in units:
            while len(u) > max_chars:  # a single run-on sentence
                head, u = u[:max_chars], u[max_chars:]
                if buf:
                    chunks.append(Chunk(len(chunks), page_no, buf))
                    buf = ""
                chunks.append(Chunk(len(chunks), page_no, head))
            if buf and len(buf) + 1 + len(u) > max_chars:
                chunks.append(Chunk(len(chunks), page_no, buf))
                buf = u
            else:
                buf = f"{buf} {u}".strip()
        if buf:
            chunks.append(Chunk(len(chunks), page_no, buf))
    return chunks


def load_document(name: str, data: bytes) -> Document:
    """Read a PDF, .txt or .md file from its bytes."""
    if name.lower().endswith(".pdf") or data[:5] == b"%PDF-":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        pages = [p.extract_text() or "" for p in reader.pages]
    else:
        text = data.decode("utf-8", errors="replace")
        # Treat form feeds or very long text as pages of ~3,000 characters, so chunks still carry a location.
        parts = text.split("\f") if "\f" in text else [text[i : i + 3000] for i in range(0, max(len(text), 1), 3000)]
        pages = parts
    doc = Document(name=name, pages=len(pages), chunks=chunk_pages(pages))
    if not doc.chunks:
        raise ValueError(f"no text could be extracted from {name} (a scanned PDF needs OCR first)")
    return doc
