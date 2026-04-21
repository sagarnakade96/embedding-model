"""
src/vector_store.py

All Pinecone interactions: index creation, vector upsert, similarity search,
health checks, and index management.

PINECONE ARCHITECTURE PRIMER:
    - Index:   The top-level container. Think of it as a table in a relational DB.
               Each index is configured with a fixed vector dimension and similarity metric.
    - Vector:  One record in the index. Consists of an ID, the embedding values,
               and a metadata dict of arbitrary key-value pairs.
    - Serverless: Pinecone's pay-per-use tier. No pods to provision; Pinecone manages
               all infrastructure. Scales automatically and costs nothing when idle.
               Ideal for learning projects and low-traffic production systems.

WHY cosine similarity (not Euclidean):
    Cosine similarity measures the angle between two vectors, ignoring their magnitude.
    This is preferable for text embeddings because the model encodes meaning in direction,
    not vector length. A short sentence and a long sentence about the same topic will
    point in roughly the same direction even if their magnitudes differ.
    Score range: 0.0 (orthogonal / unrelated) → 1.0 (identical direction).

WHY we store text in Pinecone metadata:
    Pinecone is a vector index, not a document store. After finding the nearest vectors
    to a query, we need the actual chunk text to feed to the LLM. Storing text in
    metadata avoids needing a separate database lookup — the retrieval result is
    self-contained (vector ID + score + text + source all in one response).

WHY upsert (not insert):
    Insert fails if the ID already exists. Upsert (update-or-insert) is idempotent:
    re-running the indexing script with the same documents simply overwrites identical
    records rather than duplicating them or crashing.

Usage example:
    from src.vector_store import create_index, upsert_vectors, query_vectors

    create_index()                           # run once
    stats = upsert_vectors(enriched_chunks)  # after embed_chunks_with_stats()
    results = query_vectors(query_embedding, top_k=5)
    for r in results:
        print(r['score'], r['text'][:80])
"""

import time
from typing import Any, Dict, List, Optional

from pinecone import Pinecone, ServerlessSpec

from config.settings import (
    PINECONE_API_KEY,
    PINECONE_ENVIRONMENT,
    INDEX_NAME,
    EMBEDDING_DIMENSION,
)


# ---------------------------------------------------------------------------
# Pinecone client (module-level singleton)
# ---------------------------------------------------------------------------

# One client per process. Creating the client is lightweight (no network call),
# but keeping a singleton avoids re-reading the API key on every function call
# and is consistent with how we initialise the OpenAI client in embedder.py.
_pc = Pinecone(api_key=PINECONE_API_KEY)


# ---------------------------------------------------------------------------
# Index management
# ---------------------------------------------------------------------------

def create_index(
    index_name: str = INDEX_NAME,
    dimension: int = EMBEDDING_DIMENSION,
) -> bool:
    """
    Create a Pinecone serverless index if it does not already exist.

    Configuration choices:
        - dimension=1536: Must match the output size of text-embedding-3-small.
          If you change the embedding model, update EMBEDDING_DIMENSION in settings
          AND delete/recreate the index — you cannot change dimension after creation.
        - metric="cosine": Standard for text embeddings. See module docstring.
        - ServerlessSpec(cloud="aws"): Required for Pinecone's free serverless tier.
          The region is read from PINECONE_ENVIRONMENT in .env.

    Index creation is asynchronous: the API call returns immediately but the index
    takes a few seconds to become ready. We poll describe_index_stats() until the
    index reports itself ready before returning, so callers can safely proceed to
    upsert without a race condition.

    Args:
        index_name: Name of the index to create (default from settings).
        dimension:  Vector dimension (default from settings; must match embedding model).

    Returns:
        True if the index is ready (whether newly created or already existed).
        False if creation failed due to an API error.
    """
    try:
        existing_names = [idx.name for idx in _pc.list_indexes()]

        if index_name in existing_names:
            print(f"[vector_store] Index '{index_name}' already exists — skipping creation.")
            return True

        print(f"[vector_store] Creating index '{index_name}' ({dimension}d, cosine) ...")

        _pc.create_index(
            name=index_name,
            dimension=dimension,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region=PINECONE_ENVIRONMENT,
            ),
        )

        # Poll until the index transitions from 'initializing' to 'ready'.
        # We check every 2 seconds; most serverless indexes are ready in 10–30 s.
        # Without this wait, the first upsert call after create would hit
        # "index not ready" and fail.
        print("[vector_store] Waiting for index to become ready ...", end="", flush=True)
        while True:
            index_info = _pc.describe_index(index_name)
            if index_info.status.get("ready", False):
                break
            print(".", end="", flush=True)
            time.sleep(2)

        print(" ready.")
        print(f"[vector_store] Index '{index_name}' created successfully.")
        return True

    except Exception as e:
        print(f"\n[vector_store] Failed to create index '{index_name}': {e}")
        print("  - Check that PINECONE_API_KEY is valid.")
        print(f"  - Check that PINECONE_ENVIRONMENT ('{PINECONE_ENVIRONMENT}') matches your account region.")
        return False


def get_index(index_name: str = INDEX_NAME):
    """
    Return a handle to an existing Pinecone index.

    All vector operations (upsert, query, stats) are methods on this object.
    We create it on demand rather than caching it because the Index object
    holds a gRPC connection that can time out during long-running scripts;
    creating it fresh ensures we always have a live connection.

    Args:
        index_name: Name of the index (default from settings).

    Returns:
        A pinecone.Index object.

    Raises:
        Exception: With a descriptive message if the index does not exist
                   (most likely cause: setup_pinecone.py was never run).
    """
    try:
        return _pc.Index(index_name)
    except Exception as e:
        raise RuntimeError(
            f"Could not connect to Pinecone index '{index_name}'.\n"
            f"  Have you run: python scripts/setup_pinecone.py ?\n"
            f"  Original error: {e}"
        ) from e


# ---------------------------------------------------------------------------
# Upsert
# ---------------------------------------------------------------------------

def upsert_vectors(
    vectors_data: List[Dict[str, Any]],
    index_name: str = INDEX_NAME,
    batch_size: int = 100,
) -> Dict[str, int]:
    """
    Format and upload a list of enriched chunk dicts to Pinecone in batches.

    WHY we re-format to (id, vector, metadata) tuples:
        Pinecone's upsert API expects vectors in this specific shape. Our chunk
        dicts use different key names ('chunk_id', 'embedding') so a translation
        step is necessary. Doing it here keeps embedder.py and text_chunker.py
        unaware of Pinecone's wire format.

    WHY text is stored inside metadata (not as a separate field):
        Pinecone records have three fields: id, values (the vector), and metadata
        (a flat dict). There is no dedicated "payload" field. Storing text in metadata
        is the standard pattern — it means a single query response contains everything
        the retriever needs: the score, the text, and the source citation.

    WHY batch_size=100:
        Pinecone's recommended batch size for serverless is 100 vectors per request.
        Larger batches can hit request size limits (~2 MB per request); smaller batches
        multiply round-trip overhead. 100 is the documented sweet spot.

    Args:
        vectors_data: List of enriched chunk dicts from embedder.embed_chunks_with_stats().
                      Each dict must have: 'chunk_id', 'embedding', 'text', 'metadata'.
        index_name:   Target index (default from settings).
        batch_size:   Vectors per upsert call (default 100).

    Returns:
        Dict with 'total_upserted' (int) and 'num_batches' (int).
    """
    index = get_index(index_name)

    # Translate our internal chunk dict format into Pinecone's (id, vector, metadata) tuples.
    # Text is merged into metadata so it travels with the vector and is returned
    # in query responses — no secondary lookup needed to get the chunk content.
    pinecone_vectors = [
        (
            item["chunk_id"],
            item["embedding"],
            {**item["metadata"], "text": item["text"]},
        )
        for item in vectors_data
    ]

    total = len(pinecone_vectors)
    num_batches = (total + batch_size - 1) // batch_size  # ceiling division

    print(f"[vector_store] Upserting {total} vectors in {num_batches} batch(es) ...")

    for batch_num, start in enumerate(range(0, total, batch_size), start=1):
        batch = pinecone_vectors[start : start + batch_size]

        try:
            index.upsert(vectors=batch)
            print(f"  Batch {batch_num}/{num_batches} upserted ({len(batch)} vectors)")

            # Brief pause between batches to stay within Pinecone's write rate limits.
            # Serverless indexes allow high throughput, but a short sleep prevents
            # bursting all batches instantly, which can occasionally trigger throttling.
            if batch_num < num_batches:
                time.sleep(0.5)

        except Exception as e:
            print(f"  [vector_store] Error on batch {batch_num}: {e}")
            raise

    print(f"[vector_store] Upsert complete: {total} vectors in '{index_name}'.")
    return {"total_upserted": total, "num_batches": num_batches}


# ---------------------------------------------------------------------------
# Query
# ---------------------------------------------------------------------------

def query_vectors(
    query_vector: List[float],
    top_k: int = 5,
    index_name: str = INDEX_NAME,
    filter_dict: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Find the top_k vectors most similar to query_vector using cosine similarity.

    This is the core retrieval operation. The query vector is the embedding of
    the user's question; Pinecone returns the chunk vectors closest to it in
    the 1536-dimensional embedding space.

    Cosine similarity scores:
        ~0.9–1.0  Very high relevance (nearly identical phrasing or topic)
        ~0.7–0.9  Good relevance (same topic, different wording)
        ~0.5–0.7  Moderate relevance (related but not directly on-topic)
        <0.5      Likely irrelevant — consider raising the threshold in the retriever

    Optional metadata filtering (filter_dict):
        Pinecone supports pre-filtering by metadata before ANN search. Example:
            filter_dict={"file_type": "pdf"}  — only retrieve chunks from PDF files
            filter_dict={"source": "report.pdf"}  — restrict to one document
        This is useful when you have multiple document types in the same index
        and want to scope a query to a subset.

    Args:
        query_vector: Embedding of the user's question (List[float], length 1536).
        top_k:        Number of results to return (default from settings).
        index_name:   Index to search (default from settings).
        filter_dict:  Optional Pinecone metadata filter dict.

    Returns:
        List of result dicts, sorted by score descending. Each dict has:
            {
                "id":       "report_pdf_chunk_3",
                "score":    0.87,
                "text":     "The quarterly revenue increased by ...",
                "metadata": {"source": "report.pdf", "chunk_index": 3, ...}
            }
        Returns an empty list if the index has no vectors or no matches exceed
        the minimum similarity threshold.
    """
    index = get_index(index_name)

    try:
        response = index.query(
            vector=query_vector,
            top_k=top_k,
            include_metadata=True,
            filter=filter_dict,  # None is ignored by the Pinecone client
        )
    except Exception as e:
        print(f"[vector_store] Query failed: {e}")
        raise

    if not response.matches:
        return []

    # Restructure Pinecone's native match objects into plain dicts.
    # The native objects (ScoredVector) work fine, but plain dicts are easier
    # to serialise, log, and pass between modules without a Pinecone import.
    results: List[Dict[str, Any]] = []
    for match in response.matches:
        metadata = dict(match.metadata) if match.metadata else {}

        # 'text' was stored as a metadata field during upsert.
        # We hoist it to the top level so callers don't need to know it's
        # inside metadata — the retriever just reads result['text'].
        text = metadata.pop("text", "")

        results.append({
            "id":       match.id,
            "score":    round(match.score, 4),
            "text":     text,
            "metadata": metadata,
        })

    return results


# ---------------------------------------------------------------------------
# Stats and health
# ---------------------------------------------------------------------------

def get_index_stats(index_name: str = INDEX_NAME) -> Dict[str, Any]:
    """
    Return key statistics about the index for monitoring and debugging.

    Useful to call after indexing to confirm the expected number of vectors
    were stored, or before querying to detect an empty index (likely means
    index_documents.py was never run).

    Args:
        index_name: Index to inspect (default from settings).

    Returns:
        Dict with keys:
            'total_vector_count' (int)   — total vectors stored
            'dimension'          (int)   — vector dimension (should be 1536)
            'index_fullness'     (float) — fraction of capacity used (serverless: always 0.0)
            'namespaces'         (dict)  — per-namespace vector counts
    """
    index = get_index(index_name)

    try:
        raw = index.describe_index_stats()
    except Exception as e:
        print(f"[vector_store] Could not retrieve stats for '{index_name}': {e}")
        raise

    stats = {
        "total_vector_count": raw.total_vector_count,
        "dimension":          raw.dimension,
        # index_fullness is always 0.0 on serverless (no fixed capacity ceiling).
        # It is meaningful on pod-based indexes where it warns of approaching limits.
        "index_fullness":     raw.index_fullness,
        "namespaces":         {ns: data.vector_count for ns, data in raw.namespaces.items()},
    }

    print(
        f"[vector_store] Index '{index_name}' stats:\n"
        f"  Vectors:      {stats['total_vector_count']:,}\n"
        f"  Dimension:    {stats['dimension']}\n"
        f"  Fullness:     {stats['index_fullness']:.2%}"
    )

    return stats


def delete_all_vectors(index_name: str = INDEX_NAME) -> bool:
    """
    Delete every vector from the index, leaving the index itself intact.

    Use this when you want to re-index from scratch (e.g. after changing
    CHUNK_SIZE or EMBEDDING_MODEL) without paying to recreate the index.

    WARNING: This operation is immediate and cannot be undone. All vectors
    and their metadata are permanently deleted. The index structure (dimension,
    metric) is preserved.

    Args:
        index_name: Index to clear (default from settings).

    Returns:
        True if deletion was confirmed and succeeded.
        False if the user cancelled.
    """
    confirmation = input(
        f"\n[vector_store] WARNING: This will permanently delete ALL vectors "
        f"from '{index_name}'.\nType 'yes' to confirm, anything else to cancel: "
    ).strip().lower()

    if confirmation != "yes":
        print("[vector_store] Deletion cancelled — no data was modified.")
        return False

    index = get_index(index_name)

    try:
        # delete_all=True removes all vectors across all namespaces in one call.
        # This is faster than iterating and deleting by ID for large indexes.
        index.delete(delete_all=True)
        print(f"[vector_store] All vectors deleted from '{index_name}'.")
        return True

    except Exception as e:
        print(f"[vector_store] Deletion failed: {e}")
        raise


# ---------------------------------------------------------------------------
# Connection test
# ---------------------------------------------------------------------------

def test_pinecone_connection(index_name: str = INDEX_NAME) -> bool:
    """
    Verify the Pinecone API key is valid and the target index is reachable.

    Calls describe_index_stats(), which requires both a valid API key and an
    existing index. This is the right check for setup validation because it
    exercises the full authentication + index lookup path in one call.

    Args:
        index_name: Index to check (default from settings).

    Returns:
        True if connected and the index is accessible.
        False if any error occurred (details printed, not raised).
    """
    try:
        stats = get_index_stats(index_name)

        if stats["total_vector_count"] == 0:
            print(
                f"[vector_store] Connection OK — index '{index_name}' is empty.\n"
                f"  Run: python scripts/index_documents.py to populate it."
            )
        else:
            print(
                f"[vector_store] Connection OK — index '{index_name}' has "
                f"{stats['total_vector_count']:,} vector(s) ready for querying."
            )

        return True

    except RuntimeError as e:
        # RuntimeError is raised by get_index() when the index doesn't exist.
        print(f"[vector_store] Connection FAILED — index not found.\n  {e}")
        print("  Run: python scripts/setup_pinecone.py")
        return False

    except Exception as e:
        print(f"[vector_store] Connection FAILED: {e}")
        print("  Check PINECONE_API_KEY and PINECONE_ENVIRONMENT in .env")
        return False