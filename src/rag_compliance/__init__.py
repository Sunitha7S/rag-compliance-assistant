"""Grounded, citable retrieval-augmented QA over regulatory texts."""

from .chunking import chunk_document, normalise
from .config import Settings
from .docstore import SqliteDocumentStore
from .embeddings import EmbedderInfo, build_embedder
from .models import Answer, Chunk, Citation, ScoredChunk
from .pipeline import RagPipeline
from .retrieval import HybridRetriever, RetrievalConfig, reciprocal_rank_fusion

__version__ = "0.2.0"

__all__ = [
    "Answer",
    "Chunk",
    "Citation",
    "EmbedderInfo",
    "HybridRetriever",
    "RagPipeline",
    "RetrievalConfig",
    "ScoredChunk",
    "Settings",
    "SqliteDocumentStore",
    "build_embedder",
    "chunk_document",
    "normalise",
    "reciprocal_rank_fusion",
]
