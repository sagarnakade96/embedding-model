"""
src/retriever.py

Orchestrates the complete RAG retrieval pipeline: natural language query →
embedding → vector search → result formatting → LLM context preparation.

This is the only module that combines the other modules together. Every other
module (embedder, vector_store) is unaware of the full pipeline — they each
do one thing. This module wires them into a coherent flow.

HOW THE RETRIEVAL PIPELINE WORKS:
    1. The user's question is embedded using the same model that embedded the documents.
       This is not optional: different models produce incompatible vector spaces.
       A query embedded with model A cannot be meaningfully compared to documents
       embedded with model B — the geometry is entirely different.

    2. The query vector is sent to Pinecone, which finds the k nearest document
       chunk vectors by cosine similarity. "Nearest" = most semantically similar.

    3. The matched chunks (text + source + score) are returned to the caller, who
       can format them for display or assemble them into an LLM context window.

WHY we return scores to the caller:
    Scores let the caller make informed decisions. A result with score 0.45 is
    probably not relevant; one with 0.91 almost certainly is. Passing scores
    through allows the query script to show them, and allows future filtering
    (e.g. "discard results below 0.6") without changing this module.

DIVERSITY vs PURE SIMILARITY:
    Pure top-k by score often returns multiple chunks from the same document.
    If one document is very on-topic, all 5 slots might come from it, leaving
    the user unaware that other documents also touch on the query.
    get_diverse_results() trades a small similarity penalty for breadth across sources.

Usage example:
    from src.retriever import retrieve_and_format, retrieve_relevant_chunks

    # For the interactive query script:
    context = retrieve_and_format("What is transformer architecture?", format_for_llm=True)

    # For debugging retrieval quality (inspect scores before paying for LLM):
    chunks = retrieve_relevant_chunks("What is transformer architecture?")
    for c in chunks:
        print(c['score'], c['text'][:80])
"""

from collections import defaultdict
from typing import Any, Dict, List, Optional

from src.embedder import embed_text
from src.vector_store import query_vectors
from config.settings import TOP_K_RESULTS


# ---------------------------------------------------------------------------
# Core retrieval
# ---------------------------------------------------------------------------

def retrieve_relevant_chunks(
    query: str,
    top_k: int = TOP_K_RESULTS,
    filter_dict: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Embed a natural language query and return the most semantically similar chunks.

    This function is the bridge between the user's question and the vector index.
    It can be called independently of the LLM step — useful for inspecting what
    context the system would use before committing to a generation API call.

    CRITICAL — same model for query and documents:
        The query embedding MUST be produced by the same model (EMBEDDING_MODEL
        from settings) that was used to embed the documents during indexing.
        If you change EMBEDDING_MODEL and re-index documents, queries will
        automatically use the new model because both paths import the same constant.
        However, if documents were indexed with one model and the setting is then
        changed without re-indexing, results will be nonsensical — the vectors
        live in incompatible spaces and cosine similarity between them is meaningless.

    Args:
        query:       The user's natural language question.
        top_k:       Number of chunks to retrieve (default from settings).
        filter_dict: Optional Pinecone metadata filter, e.g. {"source": {"$eq": "doc.pdf"}}.
                     See retrieve_with_metadata_filter() for a convenience wrapper.

    Returns:
        List of result dicts sorted by similarity score descending. Each dict:
            {
                "id":       "report_pdf_chunk_3",
                "score":    0.87,
                "text":     "The quarterly revenue ...",
                "metadata": {"source": "report.pdf", "chunk_index": 3, ...}
            }
        Empty list if the index has no vectors or no chunks match the query.
    """
    print(f"[retriever] Searching for: \"{query}\"")

    # Embed the query. This single API call is cheap (~1 token for a short question,
    # a few dozen for a detailed one) but is the critical step that maps the question
    # into the same vector space as the stored document chunks.
    query_embedding = embed_text(query)

    results = query_vectors(
        query_vector=query_embedding,
        top_k=top_k,
        filter_dict=filter_dict,
    )

    print(f"[retriever] Found {len(results)} relevant chunk(s)")

    return results


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

def format_results_for_display(results: List[Dict[str, Any]]) -> str:
    """
    Format retrieved chunks into a human-readable string for CLI display and debugging.

    Includes similarity scores so the user can judge result quality at a glance.
    Scores closer to 1.0 indicate the chunk is semantically very similar to the query.

    Args:
        results: List of result dicts from retrieve_relevant_chunks().

    Returns:
        A multi-line formatted string. Returns a single message if results is empty.

    Example output:
        Result 1 (Score: 0.8923)
        Source: report.pdf | Chunk: 3 of 12

        The quarterly revenue increased by 14% year-over-year...

        ---
        Result 2 (Score: 0.7641)
        ...
    """
    if not results:
        return "No relevant documents found. Try rephrasing your question or check that documents have been indexed."

    lines: List[str] = []

    for i, result in enumerate(results):
        meta = result.get("metadata", {})
        source = meta.get("source", "unknown")
        chunk_index = meta.get("chunk_index", "?")
        total_chunks = meta.get("total_chunks", "?")
        score = result.get("score", 0.0)
        text = result.get("text", "").strip()

        lines.append(
            f"Result {i + 1} (Score: {score:.4f})\n"
            f"Source: {source} | Chunk: {chunk_index} of {total_chunks}\n"
            f"\n{text}\n"
            f"\n---"
        )

    return "\n".join(lines)


def prepare_context_for_llm(
    results: List[Dict[str, Any]],
    max_chunks: Optional[int] = None,
) -> str:
    """
    Format retrieved chunks as context text for insertion into an LLM prompt.

    This format differs from format_results_for_display() in two ways:
      1. It omits scores — scores are useful for the human operator but add
         noise for the LLM, which should focus on content, not meta-information.
      2. It includes source attribution inline so the LLM can cite sources in
         its response without needing access to the metadata dict separately.

    WHY we limit max_chunks even when top_k results are available:
        LLM context windows are finite. GPT-3.5-turbo has a 16K token limit;
        GPT-4 has 128K. Packing the prompt with too many chunks:
          (a) Increases cost (you pay per input token).
          (b) Can dilute the most relevant information with loosely related chunks
              — the "lost in the middle" problem where LLMs under-attend to context
              in the middle of a long prompt.
        If max_chunks is None we include all results; callers can tune this.

    Args:
        results:    List of result dicts from retrieve_relevant_chunks().
        max_chunks: Maximum number of chunks to include. None = include all.

    Returns:
        A formatted context string ready to embed in an LLM prompt, or an empty
        string if results is empty.
    """
    if not results:
        return ""

    # Slice to max_chunks if specified, preserving score order (best first).
    # Results from Pinecone are already sorted by score descending, so slicing
    # from the front gives us the highest-relevance chunks.
    chunks_to_use = results[:max_chunks] if max_chunks else results

    context_parts: List[str] = []

    for result in chunks_to_use:
        meta = result.get("metadata", {})
        source = meta.get("source", "unknown source")
        chunk_index = meta.get("chunk_index", "?")
        text = result.get("text", "").strip()

        context_parts.append(
            f"[Source: {source}, Chunk {chunk_index}]\n{text}"
        )

    # Double newline between chunks provides clear visual separation that
    # helps the LLM parse where one chunk ends and the next begins.
    return "\n\n".join(context_parts)


# ---------------------------------------------------------------------------
# Convenience wrapper
# ---------------------------------------------------------------------------

def retrieve_and_format(
    query: str,
    top_k: int = TOP_K_RESULTS,
    format_for_llm: bool = False,
) -> str:
    """
    Retrieve chunks and immediately format them — the most common call pattern.

    Combines retrieve_relevant_chunks() and one of the two formatters into a
    single call. Used by scripts/query.py to produce ready-to-use output without
    the caller needing to manage intermediate result lists.

    Args:
        query:         The user's natural language question.
        top_k:         Number of results to retrieve.
        format_for_llm: If True, produce LLM context format (no scores, source tags).
                        If False, produce human-readable display format (scores, dividers).

    Returns:
        Formatted string — either display text or LLM context, depending on the flag.
    """
    results = retrieve_relevant_chunks(query, top_k=top_k)

    if format_for_llm:
        return prepare_context_for_llm(results)
    else:
        return format_results_for_display(results)


# ---------------------------------------------------------------------------
# Metadata-filtered retrieval
# ---------------------------------------------------------------------------

def retrieve_with_metadata_filter(
    query: str,
    source_filter: Optional[str] = None,
    top_k: int = TOP_K_RESULTS,
) -> List[Dict[str, Any]]:
    """
    Retrieve chunks, optionally restricting the search to a specific source document.

    WHEN to use filtering vs full search:
        Full search  — the user asks a general question and you want the best
                       answer from anywhere in the index. Most queries should
                       use this path.
        Filtered     — the user explicitly scopes their question to a document:
                       "What does the privacy policy say about data retention?"
                       In that case, surfacing chunks from unrelated documents
                       would be confusing, even if their similarity score is high.

    Pinecone metadata filters use MongoDB-style operators:
        $eq  — equals          {"source": {"$eq": "policy.pdf"}}
        $ne  — not equals      {"file_type": {"$ne": "json"}}
        $in  — value in list   {"source": {"$in": ["a.pdf", "b.pdf"]}}
        $gt / $lt — numeric comparisons (useful for chunk_index ranges)

    Filtering happens BEFORE the ANN (approximate nearest neighbour) search,
    which means Pinecone only considers the filtered subset when ranking by
    similarity. This is more efficient than post-filtering the full result set.

    Args:
        query:         The user's natural language question.
        source_filter: Filename to restrict search to, e.g. "report.pdf".
                       If None, search the entire index (same as retrieve_relevant_chunks).
        top_k:         Number of results to return.

    Returns:
        List of result dicts (same shape as retrieve_relevant_chunks()).
    """
    filter_dict: Optional[Dict[str, Any]] = None

    if source_filter:
        # $eq is Pinecone's equality operator for metadata filters.
        # The value must exactly match the 'source' field stored in chunk metadata,
        # which is the filename string set during chunk_document() in text_chunker.py.
        filter_dict = {"source": {"$eq": source_filter}}
        print(f"[retriever] Applying source filter: '{source_filter}'")

    return retrieve_relevant_chunks(query, top_k=top_k, filter_dict=filter_dict)


# ---------------------------------------------------------------------------
# Diversity-aware retrieval
# ---------------------------------------------------------------------------

def get_diverse_results(
    query: str,
    top_k: int = TOP_K_RESULTS,
    max_per_source: int = 2,
) -> List[Dict[str, Any]]:
    """
    Retrieve top_k chunks while capping how many can come from the same source document.

    WHY pure top-k can be undesirable:
        If one document is highly on-topic, all top_k slots may come from it.
        The user gets a deep answer from one source but may be unaware that other
        indexed documents also cover the topic — potentially with different perspectives,
        more recent data, or complementary details.

    TRADE-OFF — diversity vs pure similarity ranking:
        This function retrieves top_k * 2 results from Pinecone, then caps each
        source at max_per_source and re-sorts. The final results are still sorted
        by similarity score, but some high-scoring chunks from a dominant source
        are replaced by lower-scoring chunks from other sources.
        The penalty in raw similarity score is real — you are consciously accepting
        slightly less-relevant chunks in exchange for breadth. Whether that is the
        right trade-off depends on the query: for a focused factual question, diversity
        hurts; for a broad research question, it helps.

    Args:
        query:          The user's natural language question.
        top_k:          Number of results to return after diversity filtering.
        max_per_source: Maximum chunks allowed from any single source document.
                        Default 2 means "at most 2 chunks per PDF/file".

    Returns:
        List of up to top_k result dicts, sorted by score descending, with no
        source appearing more than max_per_source times.
    """
    # Fetch more candidates than we need so that after capping per-source counts,
    # we still have enough results to fill top_k slots.
    # Example: top_k=5, max_per_source=2, 3 sources → we need at most 6 candidates.
    # Fetching top_k*2 is a practical heuristic; it will under-fetch if there are
    # many dominant sources, but works well for typical RAG document sets.
    candidates = retrieve_relevant_chunks(query, top_k=top_k * 2)

    # Group candidates by source document, preserving score order within each group.
    # defaultdict(list) avoids a key-existence check on every append.
    by_source: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for result in candidates:
        source = result.get("metadata", {}).get("source", "unknown")
        by_source[source].append(result)

    # From each source, keep only the top max_per_source chunks (already score-sorted).
    diverse: List[Dict[str, Any]] = []
    for source_results in by_source.values():
        diverse.extend(source_results[:max_per_source])

    # Re-sort the combined diverse list by score descending, because interleaving
    # groups destroyed the original ordering.
    diverse.sort(key=lambda r: r.get("score", 0.0), reverse=True)

    # Trim to the requested top_k.
    final = diverse[:top_k]

    sources_used = {r.get("metadata", {}).get("source", "?") for r in final}
    print(
        f"[retriever] Diverse results: {len(final)} chunk(s) from "
        f"{len(sources_used)} source(s): {', '.join(sorted(sources_used))}"
    )

    return final