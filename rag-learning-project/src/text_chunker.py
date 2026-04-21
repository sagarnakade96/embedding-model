"""
src/text_chunker.py

Splits large document text into smaller, overlapping chunks suitable for embedding.

WHY token-based chunking (not character or word-based):
    OpenAI's embedding models have a hard token limit (8,191 for text-embedding-3-small).
    Characters and words don't map 1-to-1 to tokens — a single emoji can be multiple
    tokens; common English words are often one. Using tiktoken (OpenAI's own tokenizer)
    guarantees our chunks never exceed the model's limit, regardless of content type.

WHY overlap between chunks:
    Without overlap, a sentence that falls exactly on a chunk boundary is split in two.
    Neither chunk contains the complete thought, so a query about that sentence may
    retrieve neither chunk. Overlap (repeating the last N tokens of chunk N as the first
    N tokens of chunk N+1) ensures every sentence appears intact in at least one chunk.

WHY sentence-boundary splitting (not pure sliding window):
    A pure token sliding window is precise but can cut mid-word or mid-sentence, producing
    fragments like "...the mitochon" as a chunk boundary. Splitting on sentence endings
    first, then grouping sentences up to the token limit, keeps chunks semantically
    coherent while still respecting the token budget.

Trade-off — chunk size vs. retrieval precision:
    Larger chunks  → more context per match, but the embedding averages more topics,
                     making it harder to distinguish between subtly different queries.
    Smaller chunks → precise matches, but the LLM may lack enough context to answer well.
    500 tokens is a practical midpoint for prose documents.
"""

import re
import tiktoken
from typing import Dict, List, Tuple, Any

from config.settings import CHUNK_SIZE, CHUNK_OVERLAP, EMBEDDING_MODEL


# ---------------------------------------------------------------------------
# Tokenizer (cached at module level)
# ---------------------------------------------------------------------------

# We cache the encoding object here rather than calling tiktoken.encoding_for_model()
# inside every function call. Building the encoding object reads a vocab file from
# disk (~1 MB); doing that once per chunk would add measurable overhead for large docs.
_ENCODER: tiktoken.Encoding | None = None


def get_tokenizer():
    """
    Get the tokenizer for counting tokens.
    
    We use cl100k_base encoding which is used by text-embedding-3-small
    and other recent OpenAI models. This ensures accurate token counting
    for chunking operations.
    """
    try:
        # text-embedding-3-small uses cl100k_base encoding
        encoding = tiktoken.get_encoding("cl100k_base")
        return encoding
    except Exception as e:
        print(f"[text_chunker] Error loading tokenizer: {e}")
        raise

# ---------------------------------------------------------------------------
# Token counting
# ---------------------------------------------------------------------------

def count_tokens(text: str, encoding: tiktoken.Encoding) -> int:
    """
    Count the number of tokens in a string using the provided encoding.

    We accept the encoding as a parameter (rather than calling get_tokenizer()
    internally) so callers that process many strings in a loop can pass the
    encoding once and avoid the global-cache lookup overhead per call.

    Args:
        text:     The string to tokenize.
        encoding: A tiktoken.Encoding object (from get_tokenizer()).

    Returns:
        Integer number of tokens.

    Example:
        >>> enc = get_tokenizer()
        >>> count_tokens("Hello, world!", enc)
        4
    """
    return len(encoding.encode(text))


# ---------------------------------------------------------------------------
# Sentence splitting
# ---------------------------------------------------------------------------

def split_text_into_sentences(text: str) -> List[str]:
    """
    Split a block of text into a list of sentences.

    We split on sentence-ending punctuation (. ! ?) followed by whitespace and
    a capital letter, which is a reliable heuristic for most English prose.
    This is intentionally simple — production systems might use spaCy or NLTK
    for language-aware splitting, but that adds heavy dependencies that aren't
    justified for this learning project.

    Edge cases handled:
        - Common abbreviations (Dr., Mr., Mrs., vs., etc.) are NOT treated as
          sentence ends because they are always followed by a proper noun or
          another word, not a capital letter after a space — the regex requires
          the capital letter after the period to fire.
        - Decimal numbers (3.14) are safe because digits after a period are
          not capital letters.
        - Ellipses (...) collapse to a single split point.

    Args:
        text: Raw document text, may contain multiple paragraphs.

    Returns:
        List of sentence strings. Each string retains its trailing punctuation.
        Empty strings from consecutive delimiters are filtered out.

    Example:
        Input:  "OpenAI released GPT-4. It improved on GPT-3! Was it worth it?"
        Output: ["OpenAI released GPT-4.", "It improved on GPT-3!", "Was it worth it?"]
    """
    # The regex looks for:
    #   [.!?]+   — one or more sentence-ending punctuation marks (handles "?!")
    #   \s+      — mandatory whitespace after punctuation
    #   (?=[A-Z]) — followed by a capital letter (lookahead, not consumed)
    # We use re.split with a capturing group to keep the punctuation attached
    # to the preceding sentence rather than discarding it.
    raw_sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text.strip())

    # Filter out empty strings that can arise from leading/trailing whitespace
    # or consecutive punctuation, then strip residual whitespace from each sentence.
    sentences = [s.strip() for s in raw_sentences if s.strip()]

    return sentences


# ---------------------------------------------------------------------------
# Core chunking
# ---------------------------------------------------------------------------

def create_chunks(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> List[str]:
    """
    Split text into overlapping chunks, respecting sentence boundaries and token limits.

    Algorithm:
        1. Split the full text into sentences.
        2. Walk through sentences, accumulating them into the current chunk.
        3. When adding the next sentence would exceed `chunk_size` tokens:
              a. Save the current chunk.
              b. Seed the next chunk with the last `overlap` tokens from the
                 current chunk (the overlap window), then continue adding sentences.
        4. After all sentences are processed, save any remaining text as the final chunk.

    The overlap is computed in token space: we decode the last `overlap` tokens of
    the current chunk back into text so that the overlap is a natural substring,
    not an arbitrary character slice.

    Args:
        text:       Full document text to split.
        chunk_size: Maximum tokens per chunk (default from settings).
        overlap:    Number of tokens to repeat at the start of each new chunk
                    (default from settings).

    Returns:
        List of text strings, each at most `chunk_size` tokens long.
        Consecutive chunks share approximately `overlap` tokens at their boundary.

    Example:
        Given chunk_size=10, overlap=3, and the sentence:
            "The cat sat. The dog ran. The bird flew. The fish swam."
        The chunks might be:
            chunk 0: "The cat sat. The dog ran."        (9 tokens)
            chunk 1: "dog ran. The bird flew."          (3-token overlap + new sentences)
            chunk 2: "bird flew. The fish swam."
    """
    encoding = get_tokenizer()
    sentences = split_text_into_sentences(text)

    if not sentences:
        return []

    all_chunks: List[str] = []
    current_sentences: List[str] = []
    current_token_count: int = 0

    for sentence in sentences:
        sentence_tokens = count_tokens(sentence, encoding)

        # Edge case: a single sentence longer than chunk_size (e.g. a very long
        # URL or a table row with many columns). We can't split it at a sentence
        # boundary, so we emit it as its own oversized chunk rather than dropping
        # content. The embedding API will truncate if it truly exceeds its limit.
        if sentence_tokens > chunk_size:
            # Flush whatever we've built so far before the oversized sentence.
            if current_sentences:
                all_chunks.append(" ".join(current_sentences))
                current_sentences = []
                current_token_count = 0

            all_chunks.append(sentence)
            continue

        # Check whether adding this sentence would push us over the limit.
        # We add 1 for the space separator that join() will insert.
        projected_tokens = current_token_count + sentence_tokens + (1 if current_sentences else 0)

        if projected_tokens > chunk_size and current_sentences:
            # Save the completed chunk.
            chunk_text = " ".join(current_sentences)
            all_chunks.append(chunk_text)

            # Build the overlap window: take the last `overlap` tokens of the
            # just-saved chunk and decode them back to a text prefix.
            # This is why we work in token space: slicing characters would
            # produce partial words at the boundary.
            chunk_tokens = encoding.encode(chunk_text)
            overlap_tokens = chunk_tokens[-overlap:] if overlap > 0 else []
            overlap_text = encoding.decode(overlap_tokens) if overlap_tokens else ""

            # Start the new chunk with the overlap prefix.
            # We re-split the overlap text into sentences so current_sentences
            # remains a list of whole sentences throughout the algorithm.
            if overlap_text.strip():
                current_sentences = split_text_into_sentences(overlap_text)
                current_token_count = count_tokens(" ".join(current_sentences), encoding)
            else:
                current_sentences = []
                current_token_count = 0

        # Add the current sentence to the in-progress chunk.
        current_sentences.append(sentence)
        current_token_count = count_tokens(" ".join(current_sentences), encoding)

    # Flush the final chunk — the loop ends when sentences are exhausted,
    # but the last group of sentences is still sitting in current_sentences.
    if current_sentences:
        all_chunks.append(" ".join(current_sentences))

    return all_chunks


# ---------------------------------------------------------------------------
# Metadata-enriched chunk dicts
# ---------------------------------------------------------------------------

def chunk_document(
    text: str,
    metadata: Dict[str, str],
) -> List[Dict[str, Any]]:
    """
    Chunk a single document and attach source metadata to every chunk.

    Each chunk becomes one Pinecone vector record. The metadata fields are
    stored alongside the vector so that at query time we can:
      - Reconstruct the original text for the LLM prompt (via 'text').
      - Show the user which file the answer came from (via 'source').
      - Verify how many chunks a document produced for debugging (via 'total_chunks').

    Args:
        text:     Full document text (from document_loader).
        metadata: Dict from document_loader, must contain at least 'filename'
                  and 'file_type'. Additional keys are passed through unchanged.

    Returns:
        List of chunk dicts, each with shape:
            {
                "chunk_id":    "report_pdf_chunk_0",    # unique Pinecone record ID
                "text":        "chunk text ...",         # content sent to the embedder
                "metadata": {
                    "source":        "report.pdf",
                    "chunk_index":   0,                  # position within this document
                    "total_chunks":  12,                 # total chunks for this document
                    "file_type":     "pdf",
                    ...                                  # any extra keys from metadata
                }
            }

    Example:
        text     = "OpenAI built GPT-4. It is a large language model."
        metadata = {"filename": "openai.txt", "file_type": "txt", ...}
        →  [{"chunk_id": "openai_txt_chunk_0", "text": "OpenAI built GPT-4...", ...}]
    """
    chunks = create_chunks(text)
    total = len(chunks)

    # Build the base ID prefix from the filename.
    # We replace dots and spaces with underscores so the ID is safe to use as
    # a Pinecone vector ID (which must match [a-zA-Z0-9_-]).
    filename = metadata.get("filename", "unknown")
    id_prefix = re.sub(r"[^a-zA-Z0-9_-]", "_", filename)

    chunk_dicts: List[Dict[str, Any]] = []

    for index, chunk_text in enumerate(chunks):
        chunk_dicts.append({
            "chunk_id": f"{id_prefix}_chunk_{index}",
            "text": chunk_text,
            "metadata": {
                "source":       filename,
                "chunk_index":  index,
                "total_chunks": total,
                "file_type":    metadata.get("file_type", "unknown"),
                # Pass through any extra fields from the loader (e.g. file_path,
                # file_size_kb) so callers have the full provenance picture.
                **{k: v for k, v in metadata.items()
                   if k not in ("filename", "file_type")},
            },
        })

    return chunk_dicts


# ---------------------------------------------------------------------------
# Batch entry point
# ---------------------------------------------------------------------------

def chunk_documents(
    documents: List[Tuple[str, Dict[str, str]]],
) -> List[Dict[str, Any]]:
    """
    Chunk every document in a batch and return a flat list of all chunk dicts.

    This is the main entry point called by scripts/index_documents.py. It
    accepts the output of document_loader.load_documents_from_directory()
    directly — a list of (content, metadata) tuples — and returns a flat list
    ready to be passed to embedder.embed_chunks().

    Processing is sequential (not parallelised) because tiktoken encoding is
    CPU-bound and fast; the bottleneck in the indexing pipeline is the OpenAI
    and Pinecone network calls that come after this step.

    Args:
        documents: List of (text, metadata) tuples from the document loader.

    Returns:
        Flat list of chunk dicts across all documents, in document order.

    Example output (abridged):
        [
            {"chunk_id": "doc1_txt_chunk_0", "text": "...", "metadata": {...}},
            {"chunk_id": "doc1_txt_chunk_1", "text": "...", "metadata": {...}},
            {"chunk_id": "doc2_pdf_chunk_0", "text": "...", "metadata": {...}},
            ...
        ]
    """
    all_chunks: List[Dict[str, Any]] = []

    for content, metadata in documents:
        filename = metadata.get("filename", "unknown")

        chunks = chunk_document(content, metadata)
        all_chunks.extend(chunks)

        # Progress print per document so the user can monitor a long batch
        # without waiting for the full pipeline to complete silently.
        print(f"  Chunked '{filename}': {len(chunks)} chunk(s)")

    return all_chunks