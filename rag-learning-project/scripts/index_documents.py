"""
scripts/index_documents.py

Full document ingestion pipeline: load → chunk → embed → upsert into Pinecone.

RUN ORDER:
    1. python scripts/setup_pinecone.py    (creates the index — run once)
    2. python scripts/index_documents.py   ← this script
    3. python scripts/query.py

SAFE TO RE-RUN (idempotent):
    Every chunk is assigned a deterministic ID (e.g. "report_pdf_chunk_3").
    Pinecone's upsert operation overwrites a vector if its ID already exists,
    so re-running this script after adding new documents to data/raw/ will:
      - Insert vectors for any new chunks (new documents or changed files).
      - Overwrite existing vectors with the same ID (no duplicates created).
    This makes it safe to re-run whenever the data/raw/ contents change.

COST IMPLICATION:
    Only Stage 3 (embedding) calls the OpenAI API and incurs cost.
    At $0.02 per 1M tokens and ~500 tokens per chunk:
      - 100 chunks  ≈ $0.001  (essentially free)
      - 1,000 chunks ≈ $0.01
      - 10,000 chunks ≈ $0.10
    The script shows a cost estimate and asks for confirmation before making
    any API calls, so you can abort if the number looks wrong.

TYPICAL PERFORMANCE (rough benchmarks on a standard laptop):
    Loading   : < 1 s for most document sets
    Chunking  : < 1 s for most document sets (CPU-bound, very fast)
    Embedding : ~1 s per batch of 100 chunks (network-bound, OpenAI API)
    Uploading : ~0.5 s per batch of 100 vectors (network-bound, Pinecone API)

Usage:
    python scripts/index_documents.py
"""

import os
import sys
import time

# Insert the project root so that `from config.settings import ...` and
# `from src.document_loader import ...` resolve correctly when this script
# is run from the command line (e.g. `python scripts/index_documents.py`).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import INDEX_NAME, CHUNK_SIZE, CHUNK_OVERLAP
from src.document_loader import load_documents_from_directory
from src.text_chunker import chunk_documents
from src.embedder import embed_chunks_with_stats
from src.vector_store import upsert_vectors, get_index_stats, get_index

# Absolute path to the raw data directory, derived from this script's location
# so it works regardless of which directory the user runs the script from.
DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "raw",
)

# Extensions the document loader supports — used here for pre-flight file counting.
SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".md", ".json"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _print_banner(text: str) -> None:
    """Print a section header to make multi-step terminal output easy to scan."""
    print(f"\n{'=' * 44}")
    print(f"  {text}")
    print(f"{'=' * 44}")


def _elapsed(start: float) -> str:
    """Return a human-readable elapsed time string from a time.time() start value."""
    return f"{time.time() - start:.2f}s"


def _count_supported_files(directory: str) -> int:
    """Return the number of supported files in a directory (non-recursive)."""
    try:
        return sum(
            1 for f in os.listdir(directory)
            if os.path.isfile(os.path.join(directory, f))
            and os.path.splitext(f)[1].lower() in SUPPORTED_EXTENSIONS
        )
    except FileNotFoundError:
        return 0


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Execute the four-stage indexing pipeline with progress reporting and cost confirmation.

    Stages:
        1. Load     — read all supported files from data/raw/ into memory.
        2. Chunk    — split each document into overlapping token-sized pieces.
        3. Embed    — convert each chunk into a 1536-d vector via OpenAI API.
        4. Upload   — upsert all vectors + metadata into the Pinecone index.

    Exits with code 1 at any unrecoverable failure, printing a specific message
    that tells the user which stage failed and what to check.
    """

    # -----------------------------------------------------------------------
    # Pre-flight: verify data directory and file count
    # -----------------------------------------------------------------------
    _print_banner("RAG System — Document Indexing")

    print(f"\n  Data directory:  {DATA_DIR}")
    print(f"  Pinecone index:  {INDEX_NAME}")
    print(f"  Chunk size:      {CHUNK_SIZE} tokens  (overlap: {CHUNK_OVERLAP})")

    if not os.path.isdir(DATA_DIR):
        print(
            f"\n[ERROR] Data directory not found: {DATA_DIR}\n"
            f"  Create the directory and add documents to it:\n"
            f"    mkdir -p data/raw\n"
            f"    # then copy your PDF or text files into data/raw/"
        )
        sys.exit(1)

    file_count = _count_supported_files(DATA_DIR)

    if file_count == 0:
        print(
            f"\n[ERROR] No supported files found in: {DATA_DIR}\n"
            f"  Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}\n"
            f"  Place your documents there and re-run this script."
        )
        sys.exit(1)

    print(f"\n  Found {file_count} supported file(s) to process.")

    # -----------------------------------------------------------------------
    # Stage 1: Load
    # -----------------------------------------------------------------------
    # Loading reads file bytes from disk — fast and free (no API calls).
    # We time it to establish a baseline and give the user early feedback.
    print(f"\n[1/4] Loading documents from data/raw/ ...")
    t_load = time.time()

    documents = load_documents_from_directory(DATA_DIR)

    if not documents:
        print(
            "\n[ERROR] No documents were successfully loaded.\n"
            "  Common causes:\n"
            "    • All files failed to parse (check for corrupt PDFs).\n"
            "    • Files are empty or contain only images (PyPDF2 can't OCR).\n"
            "  See the error messages above for per-file details."
        )
        sys.exit(1)

    load_elapsed = _elapsed(t_load)
    print(f"\n  Loaded {len(documents)} document(s) in {load_elapsed}.")
    print("  Files loaded:")
    for _, meta in documents:
        print(f"    • {meta['filename']}  ({meta['file_type'].upper()}, {meta['file_size_kb']} KB)")

    # -----------------------------------------------------------------------
    # Stage 2: Chunk
    # -----------------------------------------------------------------------
    # Chunking is CPU-bound (tiktoken tokenisation) with no network calls.
    # It is fast — typically < 1 s for most document sets.
    # Each chunk becomes one Pinecone vector, so chunk count determines both
    # storage cost (Pinecone) and the number of embedding API calls (OpenAI).
    print(f"\n[2/4] Chunking {len(documents)} document(s) ...")
    print(f"  Strategy: sentence-boundary splitting, {CHUNK_SIZE} tokens, {CHUNK_OVERLAP}-token overlap")
    t_chunk = time.time()

    chunks = chunk_documents(documents)

    if not chunks:
        print(
            "\n[ERROR] Chunking produced zero chunks. This should not happen if\n"
            "  documents loaded successfully. Check that document text is non-empty."
        )
        sys.exit(1)

    chunk_elapsed = _elapsed(t_chunk)
    avg_chunks = len(chunks) / len(documents)

    print(f"\n  Created {len(chunks):,} chunk(s) from {len(documents)} document(s) in {chunk_elapsed}.")
    print(f"  Average chunks per document: {avg_chunks:.1f}")

    # -----------------------------------------------------------------------
    # Stage 3: Embed (OpenAI API — costs money)
    # -----------------------------------------------------------------------
    # This is the only stage that calls an external paid API.
    # embed_chunks_with_stats() estimates and prints the cost before making
    # any calls, then asks for confirmation here so the user can abort.
    # The confirmation step is intentional friction — even small costs should
    # be consciously accepted rather than silently incurred.
    print(f"\n[3/4] Generating embeddings via OpenAI ({INDEX_NAME}) ...")
    print(f"  Model: text-embedding-3-small  |  Chunks: {len(chunks):,}")
    print("\n  NOTE: This step calls the OpenAI API and incurs a small cost.")

    confirmation = input("  Continue with embedding? (yes/no): ").strip().lower()
    if confirmation != "yes":
        print("\n  Indexing cancelled. No API calls were made.")
        sys.exit(0)

    t_embed = time.time()

    # embed_chunks_with_stats() adds an 'embedding' key to each chunk dict in-place
    # and returns the enriched list alongside usage statistics. We unpack both.
    enriched_chunks, embed_stats = embed_chunks_with_stats(chunks)

    embed_elapsed = _elapsed(t_embed)

    print(f"\n  Embedding complete in {embed_elapsed}.")
    print(f"  Chunks embedded:   {embed_stats['num_chunks']:,}")
    print(f"  Total tokens:      {embed_stats['total_tokens']:,}")
    print(f"  Estimated cost:    ${embed_stats['estimated_cost_usd']:.4f} USD")
    print(f"  API batches:       {embed_stats['num_batches']}")

    # -----------------------------------------------------------------------
    # Stage 4: Upload to Pinecone
    # -----------------------------------------------------------------------
    # Verify the index exists before attempting upload, so the error message
    # points the user to setup_pinecone.py rather than showing a raw exception.
    print(f"\n[4/4] Uploading vectors to Pinecone index '{INDEX_NAME}' ...")
    t_upload = time.time()

    try:
        get_index(INDEX_NAME)
    except RuntimeError:
        print(
            f"\n[ERROR] Pinecone index '{INDEX_NAME}' not found.\n"
            f"  Run the setup script first:\n"
            f"    python scripts/setup_pinecone.py"
        )
        sys.exit(1)

    upsert_stats = upsert_vectors(enriched_chunks, index_name=INDEX_NAME)
    upload_elapsed = _elapsed(t_upload)

    print(f"\n  Uploaded {upsert_stats['total_upserted']:,} vector(s) in {upload_elapsed}.")
    print(f"  Pinecone batches:  {upsert_stats['num_batches']}")

    # -----------------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------------
    # Read live stats from Pinecone to confirm the upserted count landed.
    # The total_vector_count may be higher than what we just upserted if the
    # index already held vectors from a previous indexing run.
    try:
        index_stats = get_index_stats(INDEX_NAME)
        total_in_index = index_stats.get("total_vector_count", "unknown")
    except Exception:
        total_in_index = "unknown (stats unavailable)"

    total_elapsed = (
        float(_elapsed(t_load).rstrip("s"))
        + float(chunk_elapsed.rstrip("s"))
        + float(embed_elapsed.rstrip("s"))
        + float(upload_elapsed.rstrip("s"))
    )

    _print_banner("Indexing Complete!")
    print(
        f"\n  Summary:"
        f"\n    Documents processed:  {len(documents)}"
        f"\n    Chunks created:       {len(chunks):,}"
        f"\n    Vectors in index:     {total_in_index}"
        f"\n    Estimated cost:       ${embed_stats['estimated_cost_usd']:.4f} USD"
        f"\n    Total time:           {total_elapsed:.2f}s"
        f"\n"
        f"\n  Stage breakdown:"
        f"\n    Loading:              {load_elapsed}"
        f"\n    Chunking:             {chunk_elapsed}"
        f"\n    Embedding:            {embed_elapsed}"
        f"\n    Uploading:            {upload_elapsed}"
        f"\n"
        f"\n  Next step:"
        f"\n    python scripts/query.py"
    )
    print(f"\n{'=' * 44}\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        # Ctrl+C is most likely during the embedding stage (which can take minutes
        # for large document sets). Print a clean message rather than a traceback.
        # Any vectors already upserted before the interrupt remain in Pinecone —
        # re-running the script will fill in the rest (upsert is idempotent).
        print("\n\nIndexing cancelled by user.")
        print("Tip: any vectors already uploaded are safe — re-run to finish indexing.")
        sys.exit(0)
    except Exception as e:
        print(f"\n\nIndexing failed: {e}")
        print(
            "\nTroubleshooting:"
            "\n  1. Verify OPENAI_API_KEY and PINECONE_API_KEY in .env"
            "\n  2. Confirm data/raw/ contains supported files (.txt, .pdf, .md, .json)"
            "\n  3. Confirm the Pinecone index exists: python scripts/setup_pinecone.py"
            "\n  4. Check your OpenAI account has available credits"
        )
        sys.exit(1)