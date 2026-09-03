"""Okapi BM25, implemented directly.

Written out rather than pulled from a library for two reasons: it removes a
dependency from the retrieval hot path, and BM25 is the lexical half of the
hybrid retriever, so its behaviour needs to be inspectable when retrieval
quality regresses.
"""

from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN_RE = re.compile(r"[0-9a-zà-öø-ÿ]+", re.IGNORECASE)

# Kept intentionally small. Aggressive stop-word removal hurts on legal text,
# where "right to be forgotten" and "shall not" carry real meaning.
_STOPWORDS = frozenset(
    ["a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is", "it", "of", "on", "or", "that", "the", "to", "with", "der", "die", "das", "und", "ist", "im", "den", "von", "zu", "mit", "fuer", "für", "auf", "dem", "des"]
)


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens with stop-words removed.

    German umlauts are inside the character class so ``Meldefristen`` and
    ``Datenschutzbehörde`` survive intact — splitting on them would break the
    German half of a bilingual corpus.
    """
    return [t for t in (m.group(0).lower() for m in _TOKEN_RE.finditer(text)) if t not in _STOPWORDS]


class BM25Index:
    """An in-memory BM25 index over a fixed document set.

    Parameters follow the standard Okapi defaults: ``k1`` controls term
    frequency saturation, ``b`` controls length normalisation.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 < 0:
            raise ValueError("k1 must not be negative")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must lie in [0, 1]")
        self.k1 = k1
        self.b = b
        self.doc_ids: list[str] = []
        self._tfs: list[Counter[str]] = []
        self._lengths: list[int] = []
        self._df: Counter[str] = Counter()
        self._avg_len: float = 0.0

    def __len__(self) -> int:
        return len(self.doc_ids)

    def add(self, doc_id: str, text: str) -> None:
        tokens = tokenize(text)
        tf = Counter(tokens)
        self.doc_ids.append(doc_id)
        self._tfs.append(tf)
        self._lengths.append(len(tokens))
        for term in tf:
            self._df[term] += 1
        total = sum(self._lengths)
        self._avg_len = total / len(self._lengths) if self._lengths else 0.0

    def _idf(self, term: str) -> float:
        """Robertson/Sparck-Jones IDF with the standard +1 smoothing.

        The ``+1`` inside the log keeps the value positive for terms that appear
        in more than half the corpus, which would otherwise score negative and
        let a common term actively push a document down the ranking.
        """
        n = len(self.doc_ids)
        df = self._df.get(term, 0)
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        """Return ``(doc_id, score)`` sorted by descending score."""
        terms = tokenize(query)
        if not terms or not self.doc_ids:
            return []

        scores: list[tuple[str, float]] = []
        for i, tf in enumerate(self._tfs):
            length = self._lengths[i]
            norm = (
                self.k1 * (1.0 - self.b + self.b * (length / self._avg_len))
                if self._avg_len > 0
                else self.k1
            )
            total = 0.0
            for term in terms:
                freq = tf.get(term, 0)
                if freq:
                    total += self._idf(term) * (freq * (self.k1 + 1.0)) / (freq + norm)
            if total > 0.0:
                scores.append((self.doc_ids[i], total))

        scores.sort(key=lambda pair: (-pair[1], pair[0]))
        return scores[:top_k]
