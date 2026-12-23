"""
graphdb/embeddings.py
Chunk embeddings for semantic (vector) retrieval. Disabled when EMBED_MODEL is unset.
"""

import logging
from typing import Dict, List

from graphdb.llm import EMBED_MODEL, embed
from graphdb.model import graphdb

logger = logging.getLogger(__name__)


def embeddings_enabled() -> bool:
    return bool(EMBED_MODEL)


def embed_and_store_chunks(chunks: List[Dict]) -> int:
    """Embed chunk texts and attach the vectors to their Chunk nodes. Returns the count."""
    if not embeddings_enabled() or not chunks:
        return 0
    vectors = embed([c["text"] for c in chunks])
    graphdb.store_chunk_embeddings([c["chunk_id"] for c in chunks], vectors)
    return len(chunks)


def backfill_embeddings(batch: int = 64) -> int:
    """Embed every chunk that has no vector yet (e.g. graphs built before EMBED_MODEL was set)."""
    total = 0
    while True:
        pending = graphdb.chunks_without_embeddings(limit=batch)
        if not pending:
            return total
        total += embed_and_store_chunks(pending)
        logger.info(f"[EMBED] {total} chunks embedded so far")
