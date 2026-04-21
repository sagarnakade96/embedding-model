"""
scripts/setup_pinecone.py

One-time initialisation script for the RAG system's vector database.

RUN ORDER:
    1. python scripts/setup_pinecone.py    ← this script
    2. python scripts/index_documents.py
    3. python scripts/query.py

WHY "one-time":
    A Pinecone index is a persistent cloud resource — it survives between runs of
    your local scripts. You only need to create it once. After that, index_documents.py
    can upsert vectors into it as many times as you like.

SAFE TO RE-RUN (idempotent):
    Running this script again when the index already exists is harmless.
    vector_store.create_index() checks for existence before creating, so the index
    will never be duplicated or overwritten. Re-running is useful to verify that
    API keys are still valid or to inspect current index statistics.

Usage:
    python scripts/setup_pinecone.py
"""

import sys
import os

# Insert the project root into sys.path so that `from config.settings import ...`
# and `from src.embedder import ...` resolve correctly when this script is run
# directly from the command line (e.g. `python scripts/setup_pinecone.py`).
# Without this, Python looks for packages relative to the scripts/ directory,
# where config/ and src/ do not exist.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import INDEX_NAME, EMBEDDING_DIMENSION, PINECONE_ENVIRONMENT
from src.embedder import test_embedding_connection
from src.vector_store import create_index, test_pinecone_connection, get_index_stats


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _print_banner(text: str) -> None:
    """Print a section header to make multi-step output easier to scan."""
    print(f"\n{'=' * 44}")
    print(f"  {text}")
    print(f"{'=' * 44}")


def _abort(message: str) -> None:
    """Print a fatal error message and exit with a non-zero code."""
    print(f"\n[FATAL] {message}")
    print("Setup could not complete. Fix the issue above and re-run this script.")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Run the four-step setup sequence and print a summary on success.

    Steps:
        1. Test OpenAI API connection  — embeddings must work before Pinecone is useful.
        2. Test Pinecone API connection — confirms key and environment are valid.
        3. Create index if needed      — idempotent; skips if index already exists.
        4. Verify index                — reads live stats to confirm the index is ready.

    Exits with code 1 at the first failure so the user gets a clear signal about
    which step failed without needing to scroll through a wall of error text.
    """

    # --- Welcome ---
    _print_banner("RAG System — Pinecone Setup")
    print(
        "This script creates and verifies your Pinecone vector index.\n"
        "It is safe to re-run: existing resources will not be modified.\n"
    )
    print(f"  Index name:       {INDEX_NAME}")
    print(f"  Vector dimension: {EMBEDDING_DIMENSION}  (text-embedding-3-small)")
    print(f"  Region:           {PINECONE_ENVIRONMENT}")
    print(f"  Similarity:       cosine")

    # --- Step 1: OpenAI connection ---
    # We test OpenAI first because embeddings are the foundation of the whole system.
    # If the API key is wrong or the quota is exhausted, creating the Pinecone index
    # would be pointless — there would be no way to populate or query it.
    print("\n[1/4] Testing OpenAI API connection ...")
    openai_ok = test_embedding_connection()
    if not openai_ok:
        _abort(
            "OpenAI connection failed.\n"
            "  Troubleshooting:\n"
            "    • Check OPENAI_API_KEY in your .env file.\n"
            "    • Visit https://platform.openai.com/api-keys to verify the key.\n"
            "    • Confirm your account has available credits."
        )
    print("  OpenAI connection verified.")

    # --- Step 2: Pinecone connection ---
    # test_pinecone_connection() calls get_index_stats(), which requires:
    #   (a) a valid PINECONE_API_KEY, and (b) an existing index.
    # On first run the index doesn't exist yet, so this call is expected to fail —
    # we catch the failure gracefully and continue to the creation step.
    # On subsequent runs (index already exists), this step will succeed and give
    # us a baseline stat to compare against after creation.
    print("\n[2/4] Testing Pinecone API connection ...")
    pinecone_reachable = False
    try:
        # Import _pc to test authentication without requiring the index to exist yet.
        # We do a lightweight list_indexes() call rather than get_index_stats() because
        # the index may not exist on first run.
        from src.vector_store import _pc
        _pc.list_indexes()
        pinecone_reachable = True
        print("  Pinecone API key is valid.")
    except Exception as e:
        _abort(
            f"Pinecone connection failed: {e}\n"
            "  Troubleshooting:\n"
            "    • Check PINECONE_API_KEY in your .env file.\n"
            "    • Visit https://app.pinecone.io to verify the key.\n"
            "    • Check PINECONE_ENVIRONMENT matches your project's region."
        )

    # --- Step 3: Create index ---
    # create_index() checks if the index already exists before attempting creation,
    # so this call is idempotent. If the index exists, it prints a skip message and
    # returns True immediately. If it doesn't exist, it creates it and waits until
    # Pinecone signals it is ready before returning.
    print(f"\n[3/4] Creating index '{INDEX_NAME}' (if it does not already exist) ...")
    print(f"  dimension={EMBEDDING_DIMENSION}, metric=cosine, cloud=aws, region={PINECONE_ENVIRONMENT}")

    index_created = create_index(index_name=INDEX_NAME, dimension=EMBEDDING_DIMENSION)

    if not index_created:
        _abort(
            f"Index creation failed for '{INDEX_NAME}'.\n"
            "  Troubleshooting:\n"
            "    • Confirm your Pinecone plan supports creating new indexes.\n"
            "    • Check that PINECONE_ENVIRONMENT is a valid serverless region (e.g. 'us-east-1').\n"
            "    • Visit https://app.pinecone.io to inspect your project's indexes."
        )

    # --- Step 4: Verify index ---
    # After creation (or if the index already existed), we read live stats to
    # confirm the index is accessible and report its current vector count.
    # On a fresh index this will be 0 — that is expected. After running
    # index_documents.py the count will reflect the number of indexed chunks.
    print(f"\n[4/4] Verifying index '{INDEX_NAME}' ...")
    try:
        stats = get_index_stats(index_name=INDEX_NAME)
        vector_count = stats.get("total_vector_count", 0)
    except Exception as e:
        _abort(
            f"Could not read stats for '{INDEX_NAME}': {e}\n"
            "  The index may have been created but is not yet fully ready.\n"
            "  Wait 30 seconds and re-run this script."
        )

    # --- Success summary ---
    _print_banner("Setup Complete!")
    print(
        f"\n  Your Pinecone index is ready for use.\n"
        f"\n  Index details:"
        f"\n    Name:            {INDEX_NAME}"
        f"\n    Dimension:       {EMBEDDING_DIMENSION}"
        f"\n    Region:          {PINECONE_ENVIRONMENT}"
        f"\n    Vectors stored:  {vector_count:,}"
    )

    if vector_count == 0:
        print(
            f"\n  The index is empty — no documents have been indexed yet.\n"
            f"\n  Next steps:"
            f"\n    1. Place PDF or text files in:  data/raw/"
            f"\n    2. Index them:                  python scripts/index_documents.py"
            f"\n    3. Start querying:              python scripts/query.py"
        )
    else:
        print(
            f"\n  The index already contains {vector_count:,} vector(s)."
            f"\n  You can query immediately:\n"
            f"\n    python scripts/query.py\n"
            f"\n  Or add more documents and re-index:\n"
            f"\n    python scripts/index_documents.py"
        )

    print(f"\n{'=' * 44}\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        # Ctrl+C during a long wait (e.g. index creation polling) should exit
        # cleanly rather than dumping a traceback.
        print("\n\nSetup cancelled by user.")
        sys.exit(0)
    except Exception as e:
        # Any unhandled exception that escaped main() is a bug in this script.
        # Print the error clearly so it can be reported or debugged.
        print(f"\n\nUnexpected error during setup: {e}")
        print("Please report this issue at: https://github.com/anthropics/claude-code/issues")
        sys.exit(1)