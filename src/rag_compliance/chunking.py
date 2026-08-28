"""Structure-aware chunking for regulatory text.

Naive fixed-size chunking is the single most common cause of bad RAG on legal
corpora: it splits an article away from its own numbering, so a retrieved
passage can no longer be cited. This module first tries to segment on the
article/paragraph structure that GDPR- and AI-Act-style texts actually use,
and only falls back to fixed-size windows for unstructured prose.
"""

from __future__ import annotations

import re
import unicodedata

from .models import Chunk

# "Article 33" / "Artikel 33" / "Art. 33" at the start of a line.
_ARTICLE_RE = re.compile(
    r"^\s*(?:Article|Artikel|Art\.)\s+(\d+[a-z]?)\s*", re.IGNORECASE | re.MULTILINE
)
# A numbered paragraph such as "1." or "(2)" opening a line.
_PARAGRAPH_RE = re.compile(r"^\s*(?:\((\d+)\)|(\d+)\.)\s+", re.MULTILINE)

_WHITESPACE_RE = re.compile(r"[ \t\r\f\v]+")
_BLANKLINES_RE = re.compile(r"\n{3,}")


def normalise(text: str) -> str:
    """Canonicalise unicode and collapse redundant whitespace.

    NFKC matters here: EUR-Lex exports carry non-breaking spaces and typographic
    dashes that otherwise fragment tokenisation between the indexing and query
    paths.
    """
    text = unicodedata.normalize("NFKC", text)
    text = text.replace(" ", " ")
    text = _WHITESPACE_RE.sub(" ", text)
    text = _BLANKLINES_RE.sub("\n\n", text)
    return text.strip()


def _split_words(text: str) -> list[str]:
    return text.split()


def _window(words: list[str], size: int, overlap: int) -> list[list[str]]:
    """Split ``words`` into overlapping windows.

    ``overlap`` is clamped below ``size`` so the stride is always positive; an
    overlap >= size would otherwise loop forever.
    """
    if size <= 0:
        raise ValueError("size must be positive")
    if overlap < 0:
        raise ValueError("overlap must not be negative")
    overlap = min(overlap, size - 1)
    stride = size - overlap

    out: list[list[str]] = []
    for start in range(0, max(len(words), 1), stride):
        piece = words[start : start + size]
        if piece:
            out.append(piece)
        if start + size >= len(words):
            break
    return out


def _segment_articles(text: str) -> list[tuple[str | None, str]]:
    """Return ``(article_number, body)`` pairs in document order."""
    matches = list(_ARTICLE_RE.finditer(text))
    if not matches:
        return [(None, text)]

    segments: list[tuple[str | None, str]] = []
    preamble = text[: matches[0].start()].strip()
    if preamble:
        segments.append((None, preamble))

    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[match.end() : end].strip()
        if body:
            segments.append((match.group(1), body))
    return segments


def _segment_paragraphs(body: str) -> list[tuple[str | None, str]]:
    """Split an article body into its numbered paragraphs."""
    matches = list(_PARAGRAPH_RE.finditer(body))
    if not matches:
        return [(None, body)]

    segments: list[tuple[str | None, str]] = []
    lead = body[: matches[0].start()].strip()
    if lead:
        segments.append((None, lead))

    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        number = match.group(1) or match.group(2)
        piece = body[match.end() : end].strip()
        if piece:
            segments.append((number, piece))
    return segments


def chunk_document(
    doc_id: str,
    text: str,
    *,
    max_words: int = 220,
    overlap_words: int = 40,
    source_url: str | None = None,
) -> list[Chunk]:
    """Chunk one document into citable units.

    Structural segments shorter than ``max_words`` are emitted whole, which is
    what keeps ``Art. 33(1)`` retrievable as a single coherent passage. Longer
    segments are windowed, and every resulting window inherits the article and
    paragraph labels of its parent so citations survive the split.
    """
    text = normalise(text)
    if not text:
        return []

    chunks: list[Chunk] = []
    ordinal = 0

    for article, body in _segment_articles(text):
        for paragraph, piece in _segment_paragraphs(body):
            words = _split_words(piece)
            if not words:
                continue
            for window in _window(words, max_words, overlap_words):
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc_id}::{ordinal}",
                        doc_id=doc_id,
                        text=" ".join(window),
                        ordinal=ordinal,
                        article=article,
                        paragraph=paragraph,
                        source_url=source_url,
                    )
                )
                ordinal += 1

    return chunks
