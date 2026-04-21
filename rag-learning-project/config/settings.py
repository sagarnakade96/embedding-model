"""
config/settings.py

Central configuration module for the RAG learning project.

All environment variables are read from a .env file (via python-dotenv) and
exposed as typed module-level constants. Every other module should import
from here — never call os.getenv() directly elsewhere in the codebase.

Centralising config here means:
  - There is exactly one place to look when a value is wrong.
  - Missing required variables cause a clear error at import time, not a
    cryptic AttributeError or API rejection deep inside the pipeline.
  - Changing a default (e.g. switching embedding models) requires editing
    one file, not hunting through multiple scripts.
"""

import os
import sys
from dotenv import load_dotenv

# Load the .env file into os.environ BEFORE any os.getenv() call below.
# load_dotenv() is a no-op if .env doesn't exist, so it's safe to call
# unconditionally — the validation step below will catch missing values.
load_dotenv()


# ---------------------------------------------------------------------------
# Validation helper
# ---------------------------------------------------------------------------

def validate_required_env(var_name: str, env_value: str) -> str:
    """
    Assert that a required environment variable is present and non-empty.

    We validate required variables (API keys, index name) at startup rather
    than at the point of use because:
      - A missing key discovered mid-pipeline wastes time (documents already
        loaded and chunked before the error surfaces).
      - The error message here names the exact variable and tells the user
        where to set it, which os.environ[key] KeyError does not.

    Args:
        var_name:  The name of the environment variable (used in the error message).
        env_value: The value returned by os.getenv() — may be None or empty string.

    Returns:
        The validated, non-empty string value.

    Side effects:
        Prints an error message and calls sys.exit(1) if validation fails,
        terminating the process immediately with a non-zero exit code so that
        shell scripts and CI pipelines detect the failure.
    """
    if not env_value or not env_value.strip():
        print(
            f"\n[CONFIG ERROR] Required environment variable '{var_name}' is missing or empty.\n"
            f"  1. Copy .env.example to .env:  cp .env.example .env\n"
            f"  2. Open .env and set {var_name}=<your value>\n"
        )
        sys.exit(1)

    return env_value.strip()


# ---------------------------------------------------------------------------
# API Keys (required — no defaults possible, validation exits on failure)
# ---------------------------------------------------------------------------

# Your OpenAI API key. Used for both the Embeddings API (indexing) and the
# Chat Completions API (answer generation). Get yours at:
# https://platform.openai.com/api-keys
OPENAI_API_KEY: str = validate_required_env(
    "OPENAI_API_KEY",
    os.getenv("OPENAI_API_KEY", ""),
)

# Your Pinecone API key. Used to authenticate every read/write to the vector
# index. Get yours at: https://app.pinecone.io → API Keys tab.
PINECONE_API_KEY: str = validate_required_env(
    "PINECONE_API_KEY",
    os.getenv("PINECONE_API_KEY", ""),
)


# ---------------------------------------------------------------------------
# Pinecone index settings (required — but have sensible defaults)
# ---------------------------------------------------------------------------

# The cloud region where your Pinecone serverless index lives.
# Must match the region you selected when creating the index in the dashboard.
# Default matches the Pinecone free-tier default region.
PINECONE_ENVIRONMENT: str = os.getenv("PINECONE_ENVIRONMENT", "us-east-1").strip()

# The name of the Pinecone index that stores our document vectors.
# setup_pinecone.py creates this index if it doesn't already exist.
# Changing this without re-creating the index will result in "index not found" errors.
INDEX_NAME: str = os.getenv("INDEX_NAME", "rag-demo").strip()


# ---------------------------------------------------------------------------
# Model names
# ---------------------------------------------------------------------------

# OpenAI embedding model used to convert text chunks into vectors.
# "text-embedding-3-small" produces 1536-dimensional vectors at $0.02/1M tokens.
# If you change this, you MUST re-index all documents — embeddings from different
# models are not compatible and cannot be compared in the same vector space.
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small").strip()

# OpenAI chat model used to generate answers from retrieved context.
# "gpt-3.5-turbo" is cost-effective for learning; swap to "gpt-4o" for
# higher-quality answers at roughly 10x the cost.
LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-3.5-turbo").strip()


# ---------------------------------------------------------------------------
# Chunking parameters (optional — tunable without re-creating the index)
# ---------------------------------------------------------------------------

# Maximum number of tokens per chunk sent to the embedding model.
# Smaller chunks = more precise retrieval but more vectors to store and search.
# Larger chunks = more context per match but noisier similarity scores.
# 500 tokens ≈ 375 words, which is roughly one or two dense paragraphs.
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "500"))

# Number of tokens shared between consecutive chunks (sliding window overlap).
# Without overlap, a sentence that falls exactly on a chunk boundary would be
# split and partially missing from both adjacent chunks.
# 50 tokens ≈ 2–3 sentences, enough to preserve boundary context.
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))


# ---------------------------------------------------------------------------
# Retrieval parameters (optional — tunable per query without re-indexing)
# ---------------------------------------------------------------------------

# Number of chunks to retrieve from Pinecone for each user question.
# These chunks are injected as context into the LLM prompt.
# Higher values give the LLM more context but increase token usage and cost.
# Lower values are faster and cheaper but may miss relevant information.
TOP_K_RESULTS: int = int(os.getenv("TOP_K_RESULTS", "5"))


# ---------------------------------------------------------------------------
# Fixed constants (not user-configurable)
# ---------------------------------------------------------------------------

# The vector dimension produced by text-embedding-3-small.
# This value is fixed by the model — it cannot be changed via .env.
# It must match the `dimension` parameter used when creating the Pinecone index
# in setup_pinecone.py. If you switch to a different embedding model, update
# this constant AND re-create the Pinecone index with the new dimension.
EMBEDDING_DIMENSION: int = 1536


# ---------------------------------------------------------------------------
# Startup summary (printed once at import time for transparency)
# ---------------------------------------------------------------------------

# We print a summary when this module is first imported so that every script
# shows its active configuration at the top of its output.
# This makes it easy to confirm which index and models are in use without
# reading the .env file manually — especially useful when running multiple
# experiments with different configurations.
print(
    f"[config] index={INDEX_NAME} | embed={EMBEDDING_MODEL} | "
    f"llm={LLM_MODEL} | chunk={CHUNK_SIZE}/{CHUNK_OVERLAP} | top_k={TOP_K_RESULTS}"
)


# ---------------------------------------------------------------------------
# Usage example (for reference when importing this module)
# ---------------------------------------------------------------------------
#
# In any other module:
#
#   from config.settings import (
#       OPENAI_API_KEY,
#       PINECONE_API_KEY,
#       INDEX_NAME,
#       EMBEDDING_MODEL,
#       CHUNK_SIZE,
#       CHUNK_OVERLAP,
#       TOP_K_RESULTS,
#       EMBEDDING_DIMENSION,
#   )
#
# All values are already validated and typed — no further checks needed.
