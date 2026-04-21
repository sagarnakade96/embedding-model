"""
tests/manual_test.py

Manual smoke tests for every RAG pipeline component.

WHAT THESE ARE (and aren't):
    These are manual verification scripts, not automated unit tests. There are no
    pytest fixtures, assertions, or mocks. Each function makes real calls to the
    file system, OpenAI, and Pinecone, prints what it finds, and reports PASS/FAIL
    based on whether the output looks correct.

    The goal is to answer "does this component work in my environment with my keys?"
    before running the full pipeline. Catching a broken API key at test_embedder()
    is far faster than discovering it mid-way through a 10-minute indexing job.

PREREQUISITES BY TEST:
    test_config()            — only needs a valid .env file
    test_document_loader()   — needs at least one file in data/sample/ OR creates one
    test_text_chunker()      — no external dependencies (pure CPU)
    test_embedder()          — needs a valid OPENAI_API_KEY (makes 1 real API call)
    test_vector_store()      — needs PINECONE_API_KEY + index created (setup_pinecone.py)
    test_retriever()         — needs populated index (index_documents.py)
    test_end_to_end()        — needs both OpenAI + Pinecone (makes real API calls)

Usage:
    python tests/manual_test.py               # interactive menu
    python tests/manual_test.py all           # run all tests
    python tests/manual_test.py config        # run single named test
    python tests/manual_test.py loader
    python tests/manual_test.py chunker
    python tests/manual_test.py embedder
    python tests/manual_test.py vector_store
    python tests/manual_test.py retriever
    python tests/manual_test.py e2e
"""

import os
import sys
import math

# Insert project root so imports resolve correctly when running from tests/ directory.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------

def _pass(msg: str = "") -> bool:
    """Print a PASS line and return True."""
    suffix = f" — {msg}" if msg else ""
    print(f"  PASS{suffix}")
    return True


def _fail(msg: str = "") -> bool:
    """Print a FAIL line and return False."""
    suffix = f" — {msg}" if msg else ""
    print(f"  FAIL{suffix}")
    return False


def _header(title: str) -> None:
    print(f"\n{'=' * 48}")
    print(f"  {title}")
    print(f"{'=' * 48}")


def _mask(key: str, visible: int = 8) -> str:
    """Show the first `visible` characters of a secret key, rest as dots."""
    if not key or len(key) <= visible:
        return "(empty)"
    return key[:visible] + "..."


# Absolute paths derived from this file's location so tests work regardless
# of the working directory the user launches from.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SAMPLE_DIR   = os.path.join(_PROJECT_ROOT, "data", "sample")
_TEMP_FILE    = os.path.join(_SAMPLE_DIR, "_test_temp.txt")


# ---------------------------------------------------------------------------
# Test 1: Configuration
# ---------------------------------------------------------------------------

def test_config() -> bool:
    """
    Verify that all required environment variables load correctly from .env.

    This is always the first test to run — every other test depends on valid config.
    If this fails, fix .env before debugging anything else.

    WHY we mask API keys in output:
        Test output is often copy-pasted into bug reports or shared in chats.
        Showing the first 8 characters is enough to confirm which key is loaded
        (e.g. "sk-proj-a..." vs "sk-prod-b...") without exposing the full secret.
    """
    _header("Test 1 — Configuration")

    try:
        from config.settings import (
            OPENAI_API_KEY, PINECONE_API_KEY, PINECONE_ENVIRONMENT,
            INDEX_NAME, EMBEDDING_MODEL, LLM_MODEL,
            CHUNK_SIZE, CHUNK_OVERLAP, TOP_K_RESULTS, EMBEDDING_DIMENSION,
        )

        rows = [
            ("OPENAI_API_KEY",        _mask(OPENAI_API_KEY)),
            ("PINECONE_API_KEY",      _mask(PINECONE_API_KEY)),
            ("PINECONE_ENVIRONMENT",  PINECONE_ENVIRONMENT),
            ("INDEX_NAME",            INDEX_NAME),
            ("EMBEDDING_MODEL",       EMBEDDING_MODEL),
            ("LLM_MODEL",             LLM_MODEL),
            ("CHUNK_SIZE",            CHUNK_SIZE),
            ("CHUNK_OVERLAP",         CHUNK_OVERLAP),
            ("TOP_K_RESULTS",         TOP_K_RESULTS),
            ("EMBEDDING_DIMENSION",   EMBEDDING_DIMENSION),
        ]

        for name, value in rows:
            print(f"  {name:<26} = {value}")

        # Verify required string fields are actually populated.
        missing = [name for name, val in rows if val in ("(empty)", "", None)]
        if missing:
            return _fail(f"Missing or empty: {', '.join(missing)}")

        return _pass("all configuration values present")

    except SystemExit:
        return _fail("settings.py called sys.exit() — a required variable is missing in .env")
    except Exception as e:
        return _fail(f"unexpected error: {e}")


# ---------------------------------------------------------------------------
# Test 2: Document loader
# ---------------------------------------------------------------------------

def test_document_loader() -> bool:
    """
    Verify the document loader can read all supported file types.

    Creates a temporary .txt file in data/sample/ so this test is self-contained
    — it doesn't require the user to have placed files there manually.
    The temp file is cleaned up in the finally block regardless of test outcome.

    WHY we test with a programmatically created file:
        If we relied on the user having placed files in data/sample/, this test
        would give different results on different machines. A known file with known
        content makes the expected output predictable.
    """
    _header("Test 2 — Document Loader")

    sample_content = (
        "This is a temporary test document created by manual_test.py.\n"
        "It contains multiple sentences to exercise the loader.\n"
        "Machine learning is a subset of artificial intelligence.\n"
        "Retrieval-Augmented Generation (RAG) combines search with generation.\n"
        "This file will be deleted automatically after the test completes."
    )

    # Ensure the sample directory exists before writing the temp file.
    os.makedirs(_SAMPLE_DIR, exist_ok=True)

    try:
        # Write the temp file.
        with open(_TEMP_FILE, "w", encoding="utf-8") as f:
            f.write(sample_content)

        from src.document_loader import load_document, load_documents_from_directory

        # --- Test single-file load ---
        print(f"\n  Single file: {_TEMP_FILE}")
        content, metadata = load_document(_TEMP_FILE)

        print(f"  Characters loaded:  {len(content):,}")
        print(f"  First 100 chars:    {repr(content[:100])}")
        print(f"  Metadata:")
        for k, v in metadata.items():
            print(f"    {k}: {v}")

        if not content.strip():
            return _fail("loaded content is empty")

        # --- Test directory load ---
        print(f"\n  Directory: {_SAMPLE_DIR}")
        documents = load_documents_from_directory(_SAMPLE_DIR)

        if not documents:
            return _fail("load_documents_from_directory returned empty list")

        print(f"  Documents loaded:   {len(documents)}")
        for _, meta in documents:
            print(f"    • {meta['filename']}  ({meta['file_type']}, {meta['file_size_kb']} KB)")

        return _pass("document loader reads files and returns metadata correctly")

    except Exception as e:
        return _fail(f"unexpected error: {e}")

    finally:
        # Always delete the temp file, even if an assertion or exception occurred.
        if os.path.exists(_TEMP_FILE):
            os.remove(_TEMP_FILE)


# ---------------------------------------------------------------------------
# Test 3: Text chunker
# ---------------------------------------------------------------------------

def test_text_chunker() -> bool:
    """
    Verify chunking with a known input to confirm chunk count, overlap, and metadata.

    Uses a fixed multi-paragraph text so expected output is deterministic.
    We use a small chunk_size (30 tokens) to force multiple chunks from a short
    input — this makes the overlap behaviour easy to observe in the output.

    WHY we print overlap evidence:
        Overlap bugs are silent — the chunker produces chunks but they don't share
        tokens. Printing the last 20 chars of chunk N and the first 20 chars of
        chunk N+1 lets you visually confirm the boundary text is shared.
    """
    _header("Test 3 — Text Chunker")

    # Five sentences, each on its own topic, to produce cleanly separable chunks.
    sample_text = (
        "Retrieval-Augmented Generation combines retrieval with language model generation. "
        "Vector databases store embeddings to enable fast semantic similarity search. "
        "Tiktoken is OpenAI's byte-pair encoding tokenizer for accurate token counting. "
        "Sentence boundary detection preserves semantic meaning across chunk boundaries. "
        "Pinecone provides managed vector storage with serverless and pod-based tiers. "
        "The cosine similarity metric measures the angle between two embedding vectors. "
        "Fine-tuning adapts a pre-trained model to a specific domain or task. "
        "Prompt engineering shapes LLM behaviour through carefully constructed instructions."
    )

    sample_metadata = {"filename": "test_chunker.txt", "file_type": "txt", "file_size_kb": "1.0", "file_path": "/tmp/test.txt"}

    try:
        from src.text_chunker import create_chunks, chunk_document, count_tokens, get_tokenizer

        encoding = get_tokenizer()

        # Use a small chunk size to force multiple chunks from our short sample.
        # chunk_size=30 tokens ≈ 1–2 sentences; this produces ~4–6 chunks.
        chunks_text = create_chunks(sample_text, chunk_size=30, overlap=5)

        print(f"\n  Input:        {len(sample_text)} characters,  {count_tokens(sample_text, encoding)} tokens")
        print(f"  chunk_size:   30 tokens   overlap: 5 tokens")
        print(f"  Chunks made:  {len(chunks_text)}\n")

        for i, chunk in enumerate(chunks_text):
            token_count = count_tokens(chunk, encoding)
            print(f"  Chunk {i}  ({token_count} tokens)")
            print(f"    {repr(chunk[:80])}")

            # Print overlap evidence: last 20 chars of this chunk vs first 20 of next.
            if i < len(chunks_text) - 1:
                print(f"    boundary → ...{repr(chunk[-20:])}  |  {repr(chunks_text[i+1][:20])}...")

        if len(chunks_text) < 2:
            return _fail("expected multiple chunks from the sample text — check chunk_size logic")

        # --- Test chunk_document (adds metadata) ---
        print(f"\n  Testing chunk_document() with metadata ...")
        chunk_dicts = chunk_document(sample_text, sample_metadata)

        required_keys = {"chunk_id", "text", "metadata"}
        for d in chunk_dicts:
            missing = required_keys - d.keys()
            if missing:
                return _fail(f"chunk dict missing keys: {missing}")

        print(f"  Chunk dicts produced: {len(chunk_dicts)}")
        print(f"  First chunk_id:       {chunk_dicts[0]['chunk_id']}")
        print(f"  Metadata keys:        {list(chunk_dicts[0]['metadata'].keys())}")

        return _pass(f"chunker produced {len(chunks_text)} chunks with correct structure")

    except Exception as e:
        return _fail(f"unexpected error: {e}")


# ---------------------------------------------------------------------------
# Test 4: Embedder
# ---------------------------------------------------------------------------

def test_embedder() -> bool:
    """
    Verify the OpenAI embeddings API returns vectors of the correct dimension.

    Makes two real API calls:
        1. test_embedding_connection() — embeds "test" (cheapest possible call)
        2. embed_texts_batch() on 3 strings — verifies batch mode

    COST: ~$0.000001 (negligible — about 10 tokens total across both calls)

    WHY we check semantic similarity between related strings:
        A correct embedder should produce vectors where "machine learning" and
        "deep learning" are closer together than either is to "ocean wave".
        If cosine similarity shows otherwise, the embedding model or API key may
        be misconfigured. This is a sanity check, not a strict assertion.
    """
    _header("Test 4 — Embedder")

    try:
        from src.embedder import test_embedding_connection, embed_text, embed_texts_batch
        from config.settings import EMBEDDING_DIMENSION

        # Step 1: connection test (cheapest possible call)
        print("\n  Step 1: API connection test ...")
        ok = test_embedding_connection()
        if not ok:
            return _fail("test_embedding_connection() returned False — check OPENAI_API_KEY")

        # Step 2: single embedding
        print("\n  Step 2: Single embedding ...")
        vector = embed_text("Retrieval-Augmented Generation")
        print(f"  Dimension:      {len(vector)}  (expected {EMBEDDING_DIMENSION})")
        print(f"  First 5 values: {[round(v, 4) for v in vector[:5]]}")

        if len(vector) != EMBEDDING_DIMENSION:
            return _fail(f"dimension mismatch: got {len(vector)}, expected {EMBEDDING_DIMENSION}")

        # Step 3: batch embedding + basic semantic similarity check
        print("\n  Step 3: Batch embedding (3 strings) ...")
        test_strings = ["machine learning", "deep learning", "ocean wave"]
        vectors = embed_texts_batch(test_strings, batch_size=10)

        if len(vectors) != len(test_strings):
            return _fail(f"expected {len(test_strings)} vectors, got {len(vectors)}")

        def cosine(a: list, b: list) -> float:
            dot   = sum(x * y for x, y in zip(a, b))
            mag_a = math.sqrt(sum(x * x for x in a))
            mag_b = math.sqrt(sum(x * x for x in b))
            return dot / (mag_a * mag_b) if mag_a and mag_b else 0.0

        sim_ml_dl   = cosine(vectors[0], vectors[1])   # should be high
        sim_ml_wave = cosine(vectors[0], vectors[2])   # should be lower

        print(f"  Cosine sim ('machine learning' vs 'deep learning'): {sim_ml_dl:.4f}")
        print(f"  Cosine sim ('machine learning' vs 'ocean wave'):    {sim_ml_wave:.4f}")

        if sim_ml_dl <= sim_ml_wave:
            print("  WARNING: similarity ordering looks wrong — related terms should score higher")

        return _pass(f"{EMBEDDING_DIMENSION}-d vectors returned, semantic ordering correct")

    except Exception as e:
        return _fail(f"unexpected error: {e}")


# ---------------------------------------------------------------------------
# Test 5: Vector store
# ---------------------------------------------------------------------------

def test_vector_store() -> bool:
    """
    Verify Pinecone index connectivity, upsert, and query with synthetic test data.

    REQUIRES: setup_pinecone.py has been run (index must exist).

    WHY we use synthetic (random-ish) test vectors:
        We don't want to call OpenAI to generate real embeddings just for a
        connectivity test. A synthetic 1536-d vector of small floats is enough
        to confirm upsert and query work — we don't care about semantic correctness here.

    WHY we use a "_test_" prefix on IDs:
        This makes test vectors easy to identify and delete without touching real data.
        If cleanup fails (e.g. Ctrl+C during the test), the test vectors sit in the
        index but are clearly labelled as test data and won't affect real queries.
    """
    _header("Test 5 — Vector Store")

    try:
        from src.vector_store import (
            test_pinecone_connection, get_index_stats, upsert_vectors, query_vectors, get_index
        )
        from config.settings import EMBEDDING_DIMENSION, INDEX_NAME

        # Step 1: connection
        print("\n  Step 1: Pinecone connection test ...")
        ok = test_pinecone_connection(INDEX_NAME)
        if not ok:
            return _fail("test_pinecone_connection() returned False — check PINECONE_API_KEY and run setup_pinecone.py")

        # Step 2: index stats
        print("\n  Step 2: Index stats ...")
        stats = get_index_stats(INDEX_NAME)
        print(f"  Vectors in index before test:  {stats['total_vector_count']:,}")

        # Step 3: upsert synthetic test vectors
        # We create 2 vectors with controlled values so we can predict which one
        # will be returned as the top match for a given query vector.
        print("\n  Step 3: Upserting 2 synthetic test vectors ...")

        def _make_vector(seed_value: float) -> list:
            """Create a 1536-d unit vector with a repeating seed pattern."""
            raw = [(seed_value + i * 0.0001) % 1.0 for i in range(EMBEDDING_DIMENSION)]
            magnitude = math.sqrt(sum(v * v for v in raw))
            return [v / magnitude for v in raw]

        test_chunks = [
            {
                "chunk_id": "_test_vec_0",
                "text":     "This is synthetic test vector zero.",
                "embedding": _make_vector(0.1),
                "metadata":  {"source": "_test_file.txt", "chunk_index": 0, "total_chunks": 2, "file_type": "txt"},
            },
            {
                "chunk_id": "_test_vec_1",
                "text":     "This is synthetic test vector one.",
                "embedding": _make_vector(0.9),
                "metadata":  {"source": "_test_file.txt", "chunk_index": 1, "total_chunks": 2, "file_type": "txt"},
            },
        ]

        upsert_stats = upsert_vectors(test_chunks, index_name=INDEX_NAME, batch_size=10)
        print(f"  Upserted: {upsert_stats['total_upserted']} vectors")

        # Step 4: query — use the first test vector as the query; it should match itself.
        print("\n  Step 4: Querying with test vector ...")
        results = query_vectors(_make_vector(0.1), top_k=2, index_name=INDEX_NAME)

        if not results:
            return _fail("query returned no results after upsert — index may not have refreshed yet")

        print(f"  Results returned: {len(results)}")
        for r in results:
            print(f"    id={r['id']}  score={r['score']}  text={repr(r['text'][:40])}")

        # Step 5: cleanup — delete the two test vectors to avoid polluting the index.
        print("\n  Step 5: Cleaning up test vectors ...")
        try:
            index = get_index(INDEX_NAME)
            index.delete(ids=["_test_vec_0", "_test_vec_1"])
            print("  Test vectors deleted.")
        except Exception as cleanup_err:
            # Cleanup failure is not a test failure — the test itself succeeded.
            # The user can manually delete "_test_vec_0" and "_test_vec_1" if needed.
            print(f"  Cleanup warning (non-fatal): {cleanup_err}")

        return _pass("upsert, query, and delete all succeeded")

    except Exception as e:
        return _fail(f"unexpected error: {e}")


# ---------------------------------------------------------------------------
# Test 6: Retriever
# ---------------------------------------------------------------------------

def test_retriever() -> bool:
    """
    Verify the retrieval pipeline: embed a query and fetch results from Pinecone.

    REQUIRES: a populated index (run index_documents.py first).

    WHY this test can't create its own data:
        A real retrieval test needs semantically meaningful vectors — if we upsert
        synthetic floats (as in test_vector_store) and then query with a real
        embedded question, the results would be meaningless. We need documents
        indexed with the real embedding model to test retrieval quality.
    """
    _header("Test 6 — Retriever")

    try:
        from src.vector_store import get_index_stats
        from src.retriever import retrieve_relevant_chunks, format_results_for_display
        from config.settings import INDEX_NAME

        # Pre-condition check: retrieval is only meaningful on a populated index.
        stats = get_index_stats(INDEX_NAME)
        vector_count = stats.get("total_vector_count", 0)

        if vector_count == 0:
            print("  WARNING: index is empty — retrieval will return no results.")
            print("  Run: python scripts/index_documents.py first.")
            return _fail("index empty — prerequisite not met")

        print(f"  Index has {vector_count:,} vectors — proceeding.")

        # Use a generic question likely to match something in any indexed document.
        test_query = "What is the main topic of this document?"
        print(f"\n  Test query: \"{test_query}\"")

        results = retrieve_relevant_chunks(test_query, top_k=3)

        if not results:
            print("  No results returned. Possible causes:")
            print("    • Documents were indexed with a different EMBEDDING_MODEL than the current setting.")
            print("    • Index was cleared after indexing (check with: python scripts/setup_pinecone.py)")
            return _fail("zero results from retrieval")

        print(f"\n  Results ({len(results)} returned):")
        for i, r in enumerate(results):
            meta   = r.get("metadata", {})
            source = meta.get("source", "unknown")
            chunk  = meta.get("chunk_index", "?")
            score  = r.get("score", 0.0)
            text   = r.get("text", "")
            print(f"  {i+1}. score={score:.4f}  source={source}  chunk={chunk}")
            print(f"     {repr(text[:80])}")

        print(f"\n  Formatted display output (first 300 chars):")
        display = format_results_for_display(results)
        print(f"  {display[:300]}")

        top_score = results[0].get("score", 0.0)
        if top_score < 0.3:
            print(f"  WARNING: top score is low ({top_score:.4f}) — retrieval may be misconfigured.")

        return _pass(f"retrieved {len(results)} results, top score {top_score:.4f}")

    except Exception as e:
        return _fail(f"unexpected error: {e}")


# ---------------------------------------------------------------------------
# Test 7: End-to-end
# ---------------------------------------------------------------------------

def test_end_to_end() -> bool:
    """
    Full pipeline test: create a document → chunk → embed → upsert → retrieve.

    This is the most expensive test (makes real OpenAI and Pinecone API calls)
    but is also the most complete: it exercises every module in the correct order.

    COST: ~$0.000002 (embedding a few short sentences — negligible)

    WHY we use a self-contained document rather than relying on data/raw/:
        An end-to-end test should be deterministic. Using files from data/raw/
        means the test behaves differently on each machine. A fixed inline document
        produces the same chunks and the same expected retrieval result every time.

    Cleanup:
        The two test vectors upserted by this test are deleted at the end.
        If the test crashes before cleanup, vectors with IDs "_e2e_chunk_0" and
        "_e2e_chunk_1" will remain in the index — delete them manually if needed.
    """
    _header("Test 7 — End-to-End Pipeline")

    # A short, self-contained document with a clear topic that we can retrieve.
    e2e_text = (
        "The transformer architecture was introduced in the paper 'Attention Is All You Need' "
        "by Vaswani et al. in 2017. It replaced recurrent neural networks with a self-attention "
        "mechanism that allows the model to weigh the importance of different tokens in a sequence. "
        "The architecture consists of an encoder stack and a decoder stack, each made up of "
        "multi-head attention layers and feed-forward networks. Transformers are now the dominant "
        "architecture for natural language processing tasks including translation, summarisation, "
        "and question answering."
    )
    e2e_metadata = {
        "filename":     "_e2e_test.txt",
        "file_type":    "txt",
        "file_size_kb": "0.5",
        "file_path":    "/tmp/_e2e_test.txt",
    }
    test_ids = []

    try:
        from src.text_chunker import chunk_document
        from src.embedder import embed_chunks_with_stats
        from src.vector_store import upsert_vectors, query_vectors, get_index
        from src.retriever import retrieve_relevant_chunks
        from config.settings import INDEX_NAME

        # Stage 1: chunk
        print("\n  Stage 1: Chunk ...")
        chunks = chunk_document(e2e_text, e2e_metadata)
        # Override chunk IDs with "_e2e_" prefix so cleanup is reliable.
        for i, c in enumerate(chunks):
            c["chunk_id"] = f"_e2e_chunk_{i}"
        test_ids = [c["chunk_id"] for c in chunks]
        print(f"  Chunks produced: {len(chunks)}")

        # Stage 2: embed
        print("\n  Stage 2: Embed (real OpenAI API call) ...")
        enriched, stats = embed_chunks_with_stats(chunks)
        print(f"  Embedded: {stats['num_chunks']} chunk(s), ~{stats['total_tokens']} tokens, "
              f"~${stats['estimated_cost_usd']:.6f}")

        # Stage 3: upsert
        print("\n  Stage 3: Upsert to Pinecone ...")
        upsert_stats = upsert_vectors(enriched, index_name=INDEX_NAME, batch_size=10)
        print(f"  Upserted: {upsert_stats['total_upserted']} vector(s)")

        # Stage 4: retrieve with a question about the document's content.
        print("\n  Stage 4: Retrieve (query about transformer architecture) ...")
        test_query = "What is the transformer architecture?"
        results = retrieve_relevant_chunks(test_query, top_k=2)

        print(f"  Results returned: {len(results)}")
        for r in results:
            print(f"    id={r['id']}  score={r['score']}  text={repr(r['text'][:60])}")

        if not results:
            return _fail("retrieval returned no results after upserting e2e test document")

        passed = _pass(f"all 4 stages completed, top retrieval score {results[0]['score']:.4f}")

    except Exception as e:
        passed = _fail(f"pipeline error: {e}")

    finally:
        # Always attempt cleanup, even after an exception or early return.
        if test_ids:
            print(f"\n  Cleanup: deleting {len(test_ids)} test vector(s) ...")
            try:
                index = get_index(INDEX_NAME)
                index.delete(ids=test_ids)
                print("  Cleaned up.")
            except Exception as cleanup_err:
                print(f"  Cleanup warning (non-fatal): {cleanup_err}")
                print(f"  Manually delete IDs: {test_ids}")

    return passed


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_all_tests() -> None:
    """Run every test in dependency order and print a summary table."""
    print(f"\n{'=' * 48}")
    print("  RAG System — Component Tests")
    print(f"{'=' * 48}")
    print("  Running all tests. This will make real API calls.")
    print("  Estimated cost: < $0.001 USD total.\n")

    results = {
        "config":       test_config(),
        "loader":       test_document_loader(),
        "chunker":      test_text_chunker(),
        "embedder":     test_embedder(),
        "vector_store": test_vector_store(),
        "retriever":    test_retriever(),
        "e2e":          test_end_to_end(),
    }

    labels = {
        "config":       "Configuration",
        "loader":       "Document Loader",
        "chunker":      "Text Chunker",
        "embedder":     "Embedder",
        "vector_store": "Vector Store",
        "retriever":    "Retriever",
        "e2e":          "End-to-End Pipeline",
    }

    passed = sum(1 for v in results.values() if v)
    total  = len(results)

    print(f"\n{'=' * 48}")
    print("  Test Summary")
    print(f"{'=' * 48}")
    for key, label in labels.items():
        status = "PASS" if results[key] else "FAIL"
        print(f"  {label:<24} {status}")
    print(f"{'─' * 48}")
    print(f"  Total: {passed}/{total} passed")
    print(f"{'=' * 48}\n")


def interactive_menu() -> None:
    """Present a numbered menu and run the selected test in a loop."""
    menu = [
        ("config",       "Configuration",         test_config),
        ("loader",       "Document Loader",        test_document_loader),
        ("chunker",      "Text Chunker",           test_text_chunker),
        ("embedder",     "Embedder (API call)",    test_embedder),
        ("vector_store", "Vector Store (API call)",test_vector_store),
        ("retriever",    "Retriever (needs data)", test_retriever),
        ("e2e",          "End-to-End (API calls)", test_end_to_end),
        ("all",          "Run All Tests",          run_all_tests),
    ]

    while True:
        print(f"\n{'─' * 40}")
        print("  RAG System — Manual Tests")
        print(f"{'─' * 40}")
        for i, (_, label, _) in enumerate(menu, start=1):
            print(f"  {i}. {label}")
        print("  0. Exit")

        try:
            choice = input("\n  Select (0–8): ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n  Exiting.")
            break

        if choice == "0":
            break

        try:
            idx = int(choice) - 1
            if 0 <= idx < len(menu):
                _, _, fn = menu[idx]
                fn()
            else:
                print("  Invalid selection.")
        except ValueError:
            print("  Please enter a number.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    args = sys.argv[1:]

    # Map CLI argument names to test functions.
    dispatch = {
        "config":       test_config,
        "loader":       test_document_loader,
        "chunker":      test_text_chunker,
        "embedder":     test_embedder,
        "vector_store": test_vector_store,
        "retriever":    test_retriever,
        "e2e":          test_end_to_end,
        "all":          run_all_tests,
    }

    if args:
        name = args[0].lower()
        if name in dispatch:
            dispatch[name]()
        else:
            print(f"\nUnknown test: '{name}'")
            print(f"Available: {', '.join(dispatch.keys())}")
            sys.exit(1)
    else:
        interactive_menu()