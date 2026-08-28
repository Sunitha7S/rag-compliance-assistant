"""Grounded, citable retrieval-augmented QA over regulatory texts."""

from .chunking import chunk_document, normalise
from .config import Settings
from .models import Answer, Chunk, Citation, ScoredChunk
from .pipeline import RagPipeline
from .retrieval import HybridRetriever, RetrievalConfig, reciprocal_rank_fusion

__version__ = "0.1.0"

__all__ = [
    "Answer",
    "Chunk",
    "Citation",
    "HybridRetriever",
    "RagPipeline",
    "RetrievalConfig",
    "ScoredChunk",
    "Settings",
    "chunk_document",
    "normalise",
    "reciprocal_rank_fusion",
]
