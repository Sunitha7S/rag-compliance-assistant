"""Domain types shared by every layer.

These are deliberately plain dataclasses rather than pydantic models: the
retrieval core must stay importable in environments where only the standard
library is available (CI, offline evaluation). Pydantic is used only at the
HTTP boundary in :mod:`rag_compliance.api`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class Chunk:
    """A retrievable unit of source text.

    ``article`` and ``paragraph`` are populated by the structure-aware chunker
    for legal texts and are what a citation ultimately points at. They are
    optional because the chunker degrades to fixed-size windows on prose that
    carries no article structure.
    """

    chunk_id: str
    doc_id: str
    text: str
    ordinal: int
    article: str | None = None
    paragraph: str | None = None
    source_url: str | None = None

    def citation_label(self) -> str:
        """Human-readable pointer, e.g. ``GDPR Art. 33(1)``."""
        if self.article is None:
            return f"{self.doc_id} #{self.ordinal}"
        if self.paragraph is None:
            return f"{self.doc_id} Art. {self.article}"
        return f"{self.doc_id} Art. {self.article}({self.paragraph})"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ScoredChunk:
    """A chunk plus the score that retrieved it.

    ``components`` keeps the per-retriever contributions (``bm25``, ``dense``,
    ``rrf``) so that a retrieval result can be explained and debugged rather
    than being an opaque float.
    """

    chunk: Chunk
    score: float
    components: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk": self.chunk.to_dict(),
            "score": self.score,
            "components": dict(self.components),
        }


@dataclass(frozen=True)
class Citation:
    """A claim in the answer tied back to the chunk that supports it."""

    chunk_id: str
    label: str
    quote: str
    source_url: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Answer:
    """The generated answer plus everything needed to audit it."""

    question: str
    text: str
    citations: list[Citation]
    retrieved: list[ScoredChunk]
    generator: str
    abstained: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "text": self.text,
            "citations": [c.to_dict() for c in self.citations],
            "retrieved": [s.to_dict() for s in self.retrieved],
            "generator": self.generator,
            "abstained": self.abstained,
        }
