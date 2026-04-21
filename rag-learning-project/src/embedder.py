"""
src/embedder.py

Converts text chunks into dense embedding vectors using the OpenAI Embeddings API,
with batching for efficiency, cost estimation for transparency, and retry logic
for resilience against transient API errors.

HOW embeddings work:
    text-embedding-3-small maps any text string to a fixed-length list of 1536 floats.
    This list encodes the semantic meaning of the text in a way that similar texts
    produce vectors that are geometrically close (high cosine similarity). Pinecone
    exploits this to find the chunks most relevant to a query vector.

WHY batching matters (time and money):
    Each API call has network round-trip overhead (~100–300 ms). Sending 1,000 texts
    one-at-a-time means 1,000 round trips. Batching 100 texts per call reduces that
    to 10 round trips — roughly 10x faster with the same total token cost.
    OpenAI also charges per token, not per request, so batching does not increase cost.

Rate limits to be aware of (as of 2024, Tier 1):
    - 3,000 requests per minute (RPM)
    - 1,000,000 tokens per minute (TPM)
    At batch_size=100 and ~500 tokens/chunk, each call uses ~50,000 tokens and counts
    as 1 request. The 0.1 s sleep between batches keeps us well within both limits.

Usage example:
    from src.embedder import embed_chunks_with_stats

    chunks = text_chunker.chunk_documents(documents)
    enriched_chunks, stats = embed_chunks_with_stats(chunks)

    print(f"Cost: ${stats['estimated_cost_usd']:.4f}")
    # Each dict in enriched_chunks now has an 'embedding' key ready for Pinecone.
"""

import time
import openai
from typing import Any, Dict, List, Tuple

from config.settings import OPENAI_API_KEY, EMBEDDING_MODEL, EMBEDDING_DIMENSION
from src.text_chunker import get_tokenizer, count_tokens


# ---------------------------------------------------------------------------
# OpenAI client (module-level singleton)
# ---------------------------------------------------------------------------

# Initialise once at import time so every function in this module shares the
# same HTTP connection pool. Re-creating the client per call would open a new
# TCP connection for each request, adding latency and wasting resources.
_client = openai.OpenAI(api_key=OPENAI_API_KEY)


# ---------------------------------------------------------------------------
# Cost constants
# ---------------------------------------------------------------------------

# Pricing for text-embedding-3-small as of early 2024 (USD per million tokens).
# Source: https://openai.com/pricing
# If OpenAI changes pricing, update this one constant rather than hunting
# through the codebase for hardcoded numbers.
_COST_PER_MILLION_TOKENS_USD = 0.02


# ---------------------------------------------------------------------------
# Single-text embedding
# ---------------------------------------------------------------------------

def embed_text(text: str) -> List[float]:
    """
    Generate an embedding vector for a single text string.

    The API returns a 1536-dimensional vector (for text-embedding-3-small) where
    each dimension represents a learned latent feature. Texts with similar meaning
    produce vectors with high cosine similarity — the foundation of semantic search.

    Whitespace is stripped before sending because the tokenizer counts leading and
    trailing whitespace as tokens; trimming them is free cost reduction.

    Args:
        text: The text to embed. Should be a single chunk, not a full document.

    Returns:
        List of 1536 floats representing the embedding vector.

    Raises:
        openai.AuthenticationError: API key is missing or invalid.
        openai.RateLimitError:      Quota exceeded — back off and retry.
        openai.APIError:            Any other OpenAI API failure.
    """
    clean_text = text.strip()

    try:
        response = _client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=clean_text,
        )
        return response.data[0].embedding

    except openai.AuthenticationError as e:
        print(
            f"\n[embedder] Authentication failed. Check that OPENAI_API_KEY in "
            f"your .env is correct and has not expired.\nDetail: {e}"
        )
        raise

    except openai.RateLimitError as e:
        print(
            f"\n[embedder] Rate limit hit. OpenAI Tier 1 allows 3,000 RPM / "
            f"1,000,000 TPM. Wait 60 seconds and retry, or reduce batch_size.\nDetail: {e}"
        )
        raise

    except openai.APIError as e:
        print(f"\n[embedder] OpenAI API error while embedding text: {e}")
        raise


# ---------------------------------------------------------------------------
# Batch embedding
# ---------------------------------------------------------------------------

def embed_texts_batch(
    texts: List[str],
    batch_size: int = 100,
) -> List[List[float]]:
    """
    Generate embeddings for a list of texts, sending them to the API in batches.

    WHY not send all texts in one call:
        The API accepts up to 2,048 inputs per request, but very large batches risk
        hitting the per-minute token limit in a single call and getting rate-limited.
        Smaller batches of 100 give fine-grained progress feedback and keep each
        individual request well within timeout limits.

    WHY the 0.1 s sleep between batches:
        At 100 chunks × 500 tokens = 50,000 tokens per call, we could send
        20 batches per second and hit the 1,000,000 TPM limit in 1 second.
        A 0.1 s pause caps throughput at ~10 batches/s (500,000 TPM) —
        well inside the limit without being unnecessarily slow.

    Args:
        texts:      List of text strings to embed.
        batch_size: Number of texts per API call. Default 100.

    Returns:
        List of embedding vectors in the same order as `texts`.
        The i-th vector corresponds to texts[i].
    """
    all_embeddings: List[List[float]] = []
    total_batches = (len(texts) + batch_size - 1) // batch_size  # ceiling division

    for batch_num, start in enumerate(range(0, len(texts), batch_size), start=1):
        batch = texts[start : start + batch_size]

        try:
            response = _client.embeddings.create(
                model=EMBEDDING_MODEL,
                input=batch,
            )

            # The API returns embeddings in the same order as the input list,
            # but we sort by index anyway as a defensive measure in case the
            # API response order ever differs (it shouldn't, but has in the past
            # with some providers).
            batch_embeddings = [item.embedding for item in sorted(response.data, key=lambda x: x.index)]
            all_embeddings.extend(batch_embeddings)

            print(f"  [embedder] Batch {batch_num}/{total_batches} embedded ({len(batch)} texts)")

            # Brief pause to respect rate limits. See module docstring for the
            # throughput math that justifies 0.1 s specifically.
            if batch_num < total_batches:
                time.sleep(0.1)

        except openai.RateLimitError:
            # On a rate limit error, wait 60 s and retry the current batch once.
            # We don't implement exponential backoff here to keep the code simple
            # for a learning project; production systems should use tenacity or similar.
            print(f"  [embedder] Rate limit hit on batch {batch_num}. Waiting 60 s...")
            time.sleep(60)

            response = _client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
            batch_embeddings = [item.embedding for item in sorted(response.data, key=lambda x: x.index)]
            all_embeddings.extend(batch_embeddings)

        except openai.APIError as e:
            print(f"  [embedder] API error on batch {batch_num}: {e}")
            raise

    return all_embeddings


# ---------------------------------------------------------------------------
# Cost estimation
# ---------------------------------------------------------------------------

def estimate_embedding_cost(num_tokens: int) -> float:
    """
    Estimate the USD cost of embedding a given number of tokens.

    Formula: cost = (num_tokens / 1_000_000) * price_per_million

    This is an estimate, not an invoice — actual cost may differ slightly
    due to rounding in the API's token counter vs. tiktoken's counter.
    Use it to sanity-check large indexing jobs before committing to them.

    Args:
        num_tokens: Total token count across all texts to be embedded.

    Returns:
        Estimated cost in USD as a float.

    Example:
        >>> estimate_embedding_cost(100_000)
        0.002   # $0.002 for 100K tokens at $0.02/1M
    """
    return (num_tokens / 1_000_000) * _COST_PER_MILLION_TOKENS_USD


# ---------------------------------------------------------------------------
# Main pipeline entry point
# ---------------------------------------------------------------------------

def embed_chunks_with_stats(
    chunks: List[Dict[str, Any]],
    batch_size: int = 100,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Embed all chunks, attach vectors to each chunk dict, and return usage statistics.

    This is the primary function called by scripts/index_documents.py. It combines
    cost estimation, batch embedding, and result enrichment into a single call so
    the indexing script doesn't need to orchestrate these steps manually.

    WHY we add the embedding directly into the chunk dict:
        Each chunk dict is eventually passed to Pinecone as a single upsert record
        containing (id, vector, metadata). Keeping the vector inside the same dict
        as the text and metadata means the upsert step is a simple transformation
        with no need to zip or re-associate separate lists.

    Args:
        chunks:     List of chunk dicts from text_chunker.chunk_documents().
                    Each must have a 'text' key.
        batch_size: Texts per API call (passed through to embed_texts_batch).

    Returns:
        A tuple of:
          - enriched_chunks: The input list, each dict now containing 'embedding': List[float].
          - stats: Dict with keys:
              'total_tokens'      (int)   — tiktoken count across all chunk texts
              'estimated_cost_usd'(float) — cost estimate in USD
              'num_chunks'        (int)   — total chunks embedded
              'num_batches'       (int)   — API calls made
    """
    texts = [chunk["text"] for chunk in chunks]

    # Count tokens before embedding so we can show the cost estimate upfront.
    # The user sees the estimate before any API call is made, giving them a
    # chance to abort if the number is surprisingly high.
    encoding = get_tokenizer()
    total_tokens = sum(count_tokens(t, encoding) for t in texts)
    estimated_cost = estimate_embedding_cost(total_tokens)
    num_batches = (len(texts) + batch_size - 1) // batch_size

    print(
        f"\n[embedder] Embedding {len(chunks)} chunks\n"
        f"  Tokens:         ~{total_tokens:,}\n"
        f"  Estimated cost: ~${estimated_cost:.4f} USD\n"
        f"  Batches:        {num_batches} × {batch_size} texts"
    )

    embeddings = embed_texts_batch(texts, batch_size=batch_size)

    # Attach each vector to its corresponding chunk dict.
    # We zip rather than index by position to make the association explicit
    # and to avoid an off-by-one if the list sizes ever diverge unexpectedly.
    for chunk, embedding in zip(chunks, embeddings):
        chunk["embedding"] = embedding

    stats: Dict[str, Any] = {
        "total_tokens":       total_tokens,
        "estimated_cost_usd": estimated_cost,
        "num_chunks":         len(chunks),
        "num_batches":        num_batches,
    }

    print(f"[embedder] Done. Actual cost will appear on your OpenAI billing dashboard.")

    return chunks, stats


# ---------------------------------------------------------------------------
# Connection test
# ---------------------------------------------------------------------------

def test_embedding_connection() -> bool:
    """
    Verify the OpenAI API key and embedding endpoint are reachable.

    Sends the smallest possible request ("test" — 1 token) and checks that
    the response contains a vector of the expected dimension. Run this during
    setup (via tests/manual_test.py) before processing any real documents.

    Returns:
        True if the API call succeeded and the vector dimension is correct.
        False if any error occurred (error message is printed, not raised).
    """
    try:
        vector = embed_text("test")

        if len(vector) != EMBEDDING_DIMENSION:
            print(
                f"[embedder] WARNING: Expected {EMBEDDING_DIMENSION}-dimensional vector "
                f"but got {len(vector)}. Check EMBEDDING_MODEL in .env."
            )
            return False

        print(
            f"[embedder] Connection OK — received {len(vector)}-dimensional vector "
            f"from model '{EMBEDDING_MODEL}'."
        )
        return True

    except openai.AuthenticationError:
        print("[embedder] Connection FAILED — invalid or missing OPENAI_API_KEY.")
        return False

    except openai.RateLimitError:
        print("[embedder] Connection FAILED — rate limit exceeded. Check your OpenAI quota.")
        return False

    except openai.APIError as e:
        print(f"[embedder] Connection FAILED — API error: {e}")
        return False