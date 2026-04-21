# RAG Learning Project

A complete **Retrieval-Augmented Generation (RAG)** system for building a personal knowledge base. Index your documents, search using semantic similarity, and generate natural language answers with source citations.

---

## Table of Contents

- [Overview](#overview)
- [Project Architecture](#project-architecture)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation & Setup](#installation--setup)
- [Detailed File Documentation](#detailed-file-documentation)
- [Usage Guide](#usage-guide)
- [Configuration](#configuration)
- [Cost Estimation](#cost-estimation)
- [Troubleshooting](#troubleshooting)

---

## Overview

This RAG system enables you to:
- **Index** documents (PDFs, text files, Markdown, JSON)
- **Search** using semantic similarity (not keyword matching)
- **Generate** natural language answers with context from your documents
- **Track** costs and performance metrics

**What is RAG?**

Retrieval-Augmented Generation combines document retrieval with large language models. Instead of relying solely on the LLM's training data, RAG retrieves relevant information from YOUR documents and uses that context to generate accurate, grounded answers.

**How it works:**
1. Documents are split into chunks and converted to vector embeddings
2. User questions are converted to the same vector format
3. Similar document chunks are retrieved using vector similarity search
4. Retrieved chunks provide context to the LLM for answer generation

---

## Project Architecture

```
User Question
    ↓
1. Embed Query (OpenAI) → Vector [0.23, -0.45, ...]
    ↓
2. Search Pinecone → Find Similar Vectors
    ↓
3. Retrieve Text Chunks → Top K Results
    ↓
4. Send to LLM (GPT-3.5) → Context + Question
    ↓
Generated Answer + Sources
```

**Key Components:**
- **OpenAI text-embedding-3-small**: Text to vectors (1536 dimensions, $0.02 per 1M tokens)
- **Pinecone**: Vector database for similarity search (Free tier: 100K vectors)
- **GPT-3.5-turbo**: Answer generation ($0.0005 per 1K input tokens)
- **Chunking**: 500-token chunks with 50-token overlap

---

## Project Structure

```
rag-learning-project/
│
├── .env.example              # Template for environment variables
├── .env                      # Your API keys (NEVER COMMIT)
├── .gitignore               # Git ignore rules
├── requirements.txt         # Python dependencies
├── README.md               # This file
│
├── config/
│   └── settings.py         # Configuration loader with validation
│
├── data/
│   ├── raw/                # Your documents (indexed files)
│   └── sample/             # Sample documents for testing
│
├── src/                    # Core modules
│   ├── __init__.py
│   ├── document_loader.py  # Load TXT, PDF, MD, JSON files
│   ├── text_chunker.py     # Split text with token counting
│   ├── embedder.py         # OpenAI embedding generation
│   ├── vector_store.py     # Pinecone operations
│   └── retriever.py        # Query processing
│
├── scripts/                # Executable scripts
│   ├── setup_pinecone.py   # One-time Pinecone setup
│   ├── index_documents.py  # Document indexing pipeline
│   └── query.py            # Interactive query interface
│
└── tests/
    └── manual_test.py      # Component testing
```

---

## Prerequisites

**Required:**
1. Python 3.8+
2. OpenAI API account with credits ($5 recommended)
3. Pinecone account (free tier available)

**Recommended:**
- VS Code with Python extension
- Git for version control

---

## Installation & Setup

### Step 1: Create Virtual Environment

```bash
# Navigate to project directory
cd rag-learning-project

# Create venv
python -m venv venv

# Activate it
# Windows:
venv\Scripts\activate

# macOS/Linux:
source venv/bin/activate
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

**Installed packages:**
- `openai>=1.12.0` - OpenAI API client
- `pinecone-client>=3.0.0` - Pinecone vector database
- `python-dotenv>=1.0.0` - Environment variables
- `PyPDF2>=3.0.1` - PDF reading
- `tiktoken>=0.5.2` - Token counting
- `httpx>=0.27.0` - HTTP client

### Step 3: Get API Keys

**OpenAI:**
1. Visit https://platform.openai.com/api-keys
2. Create new secret key
3. Copy key (format: `sk-proj-...`)
4. Add billing: https://platform.openai.com/account/billing

**Pinecone:**
1. Sign up at https://www.pinecone.io/
2. Create new project (free tier)
3. Copy API key (format: `pcsk_...`)
4. Note environment (usually `us-east-1`)

### Step 4: Configure Environment

```bash
# Copy template
cp .env.example .env
```

Edit `.env` with your keys:

```env
OPENAI_API_KEY=sk-proj-your-key-here
PINECONE_API_KEY=pcsk-your-key-here
PINECONE_ENVIRONMENT=us-east-1
INDEX_NAME=rag-demo
EMBEDDING_MODEL=text-embedding-3-small
LLM_MODEL=gpt-3.5-turbo
CHUNK_SIZE=500
CHUNK_OVERLAP=50
TOP_K_RESULTS=5
```

### Step 5: Run Setup

```bash
python scripts/setup_pinecone.py
```

Expected output:
```
[1/4] Testing OpenAI connection ... ✓
[2/4] Testing Pinecone connection ... ✓
[3/4] Creating index ... ✓
[4/4] Verifying index ... ✓

Setup Complete!
```

---

## Detailed File Documentation

### Configuration

#### `config/settings.py`
**Purpose:** Central configuration with validation

**What it does:**
- Loads environment variables from `.env`
- Validates required values exist
- Provides constants for entire application
- Exits with helpful errors if misconfigured

**Loaded settings:**
- API keys (OpenAI, Pinecone)
- Model names (embedding, LLM)
- Chunk sizes and overlap
- Index configuration

---

### Core Modules

#### `src/document_loader.py`
**Purpose:** Load documents from multiple formats

**Supported formats:**
- `.txt` - Plain text
- `.pdf` - PDF documents
- `.md` - Markdown
- `.json` - JSON data

**Key functions:**
- `load_document(path)` - Load single file with metadata
- `load_documents_from_directory(dir)` - Batch load all files

**What it returns:**
```python
(
    "Document text content...",
    {
        'filename': 'example.txt',
        'file_type': 'txt',
        'file_size': 1024
    }
)
```

---

#### `src/text_chunker.py`
**Purpose:** Split documents intelligently

**Why chunking matters:**
- Embedding models have token limits
- Smaller chunks = more precise retrieval
- Overlap preserves context across boundaries

**Strategy:**
- Target: 500 tokens per chunk
- Overlap: 50 tokens
- Sentence-boundary aware
- Uses tiktoken for accurate counting

**Key functions:**
- `get_tokenizer()` - Get OpenAI tokenizer
- `count_tokens(text)` - Count tokens accurately
- `create_chunks(text)` - Split with overlap
- `chunk_documents(docs)` - Batch process

**Example output:**
```python
{
    'chunk_id': 'file.txt_chunk_0',
    'text': 'Document content...',
    'metadata': {
        'source': 'file.txt',
        'chunk_index': 0,
        'total_chunks': 5
    }
}
```

---

#### `src/embedder.py`
**Purpose:** Generate vector embeddings

**What are embeddings?**
Numerical representations of text where similar meanings = similar vectors.

Example:
```
"machine learning" → [0.23, -0.45, ..., 0.67]  (1536 numbers)
"AI" → [0.25, -0.43, ..., 0.69]  (similar!)
"banana" → [-0.12, 0.87, ..., -0.23]  (different!)
```

**Key functions:**
- `embed_text(text)` - Single text to vector
- `embed_texts_batch(texts)` - Batch processing (efficient!)
- `estimate_embedding_cost(tokens)` - Cost calculator
- `embed_chunks_with_stats(chunks)` - Main indexing function

**Batching benefits:**
- 1000 chunks: 10 API calls instead of 1000
- Faster (30 seconds vs 5 minutes)
- Avoids rate limits

**Cost tracking:**
Every call returns:
```python
{
    'total_tokens': 8500,
    'estimated_cost': 0.00017,
    'num_chunks': 17,
    'num_batches': 1
}
```

---

#### `src/vector_store.py`
**Purpose:** All Pinecone operations

**What is Pinecone?**
Vector database optimized for similarity search using cosine similarity.

**Key functions:**
- `create_index(name, dimension)` - Create vector index
- `upsert_vectors(vectors)` - Upload vectors
- `query_vectors(query_vec, top_k)` - Search similar vectors
- `get_index_stats()` - Check index status

**Vector format:**
```python
(
    "unique_id",
    [0.23, -0.45, ...],  # 1536-dim vector
    {
        'text': 'Original text...',
        'source': 'file.txt',
        'chunk_index': 0
    }
)
```

**Similarity scores:**
- 1.0 = Identical
- 0.9+ = Highly similar
- 0.7-0.9 = Related
- <0.7 = Different topics

---

#### `src/retriever.py`
**Purpose:** End-to-end query processing

**What it does:**
Question → Embed → Search → Format results

**Key functions:**
- `retrieve_relevant_chunks(query, top_k)` - Main retrieval
- `format_results_for_display(results)` - CLI formatting
- `prepare_context_for_llm(results)` - LLM-ready context

**Critical:** Uses SAME embedding model as indexing!

**Example flow:**
```python
query = "What is machine learning?"
results = retrieve_relevant_chunks(query, top_k=5)

# Returns:
[
    {
        'id': 'ml.txt_chunk_1',
        'score': 0.923,
        'text': 'Machine learning is...',
        'metadata': {...}
    },
    ...
]
```

---

### Scripts

#### `scripts/setup_pinecone.py`
**Purpose:** One-time Pinecone index creation

**When to run:**
- First time setup
- After deleting index
- To verify connections

**What it does:**
1. Tests OpenAI API
2. Tests Pinecone API
3. Creates index (1536 dimensions, cosine metric)
4. Verifies index is ready

**Safe to re-run:** Won't delete existing data

---

#### `scripts/index_documents.py`
**Purpose:** Complete indexing pipeline

**Pipeline stages:**

**[1/4] Loading**
- Scans `data/raw/`
- Loads all supported files
- Shows progress

**[2/4] Chunking**
- Splits into 500-token chunks
- Adds 50-token overlap
- Generates chunk IDs

**[3/4] Embedding**
- Asks confirmation (shows cost)
- Batches API calls
- Tracks usage

**[4/4] Uploading**
- Uploads to Pinecone
- Uses upsert (update or insert)
- Shows progress

**Usage:**
```bash
python scripts/index_documents.py
# Type 'yes' when prompted
```

**Re-running is safe:** Updates existing, adds new chunks

---

#### `scripts/query.py`
**Purpose:** Interactive querying

**Two modes:**

**RAG Mode:**
- Retrieves chunks
- Sends to GPT-3.5-turbo
- Returns natural answer
- Cost: ~$0.0005/query

**Retrieval-Only Mode:**
- Shows raw chunks
- No LLM processing
- Free (just embedding)

**Commands:**
```
💬 Your question: What is Django?
💬 Your question: stats
💬 Your question: mode
💬 Your question: quit
```

**Usage:**
```bash
# Interactive
python scripts/query.py

# Single question
python scripts/query.py "What is ML?"

# Retrieval only
python scripts/query.py --retrieval-only "What is ML?"
```

---

#### `tests/manual_test.py`
**Purpose:** Test individual components

**Available tests:**
1. Configuration - Verify .env loaded
2. Document Loader - Test file reading
3. Text Chunker - Test chunking logic
4. Embedder - Test OpenAI API (costs ~$0.0001)
5. Vector Store - Test Pinecone (free)
6. Retriever - Test full pipeline (needs data)
7. End-to-End - Complete test (costs ~$0.001)
8. Run All Tests - Full suite

**Usage:**
```bash
python tests/manual_test.py
# Select option from menu
```

---

## Usage Guide

### Basic Workflow

**1. First Time (Once)**
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
# Edit .env with API keys
python scripts/setup_pinecone.py
```

**2. Add Documents**
```bash
# Copy files to data/raw/
copy "C:\path\to\file.pdf" data\raw\
```

**3. Index**
```bash
python scripts/index_documents.py
```

**4. Query**
```bash
python scripts/query.py
💬 Your question: What is Django?
```

**5. Add More Documents**
```bash
copy new_file.pdf data\raw\
python scripts/index_documents.py
```

---

## Configuration

### Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `OPENAI_API_KEY` | Yes | - | OpenAI API key |
| `PINECONE_API_KEY` | Yes | - | Pinecone API key |
| `PINECONE_ENVIRONMENT` | Yes | us-east-1 | Pinecone region |
| `INDEX_NAME` | Yes | rag-demo | Index name |
| `EMBEDDING_MODEL` | Yes | text-embedding-3-small | Embedding model |
| `LLM_MODEL` | Yes | gpt-3.5-turbo | LLM model |
| `CHUNK_SIZE` | No | 500 | Tokens per chunk |
| `CHUNK_OVERLAP` | No | 50 | Overlap tokens |
| `TOP_K_RESULTS` | No | 5 | Results to retrieve |

### Model Options

**Embeddings:**
- `text-embedding-3-small`: $0.02/1M tokens (recommended)
- `text-embedding-3-large`: $0.13/1M tokens (better quality)

**LLM:**
- `gpt-3.5-turbo`: $0.0005/1K in (recommended)
- `gpt-4-turbo`: $0.01/1K in (better quality)
- `gpt-4`: $0.03/1K in (best quality)

---

## Cost Estimation

### Indexing

| Documents | Size | Tokens | Cost |
|-----------|------|--------|------|
| 10 | 50 KB | 12K | $0.0002 |
| 100 | 500 KB | 120K | $0.002 |
| 1000 | 5 MB | 1.2M | $0.024 |

### Querying

**Per query:**
- Embedding: $0.00001
- LLM (GPT-3.5): $0.0005
- **Total: ~$0.0005**

**With $5 budget:**
- ~10,000 queries
- Or index ~200K tokens (~130 documents)

---

## Troubleshooting

### Common Issues

**"Authentication failed"**
- Check API keys in .env
- Verify keys on dashboards
- Ensure billing is set up (OpenAI)

**"Rate limit exceeded"**
- Wait 60 seconds
- OpenAI tier 1: 3 requests/minute
- Upgrade tier or use smaller batches

**"Index not found"**
- Run `python scripts/setup_pinecone.py`
- Check INDEX_NAME in .env

**"No relevant information found"**
- Check vectors: type `stats` in query.py
- If 0 vectors, run indexing
- Try broader questions

**"ModuleNotFoundError"**
- Activate venv: `venv\Scripts\activate`
- Install: `pip install -r requirements.txt`

**"Insufficient credits"**
- Add credits at platform.openai.com/account/billing
- Minimum $5 recommended

### Verify Setup

```bash
# 1. Test config
python tests/manual_test.py
# Select option 1

# 2. Test APIs
python scripts/setup_pinecone.py

# 3. Check documents
ls data\raw\

# 4. Check index
python scripts/query.py
# Type: stats
```

---

## Learning Resources

- [What is RAG?](https://www.pinecone.io/learn/retrieval-augmented-generation/)
- [Vector Embeddings](https://www.pinecone.io/learn/vector-embeddings/)
- [OpenAI Embeddings](https://platform.openai.com/docs/guides/embeddings)
- [Pinecone Docs](https://docs.pinecone.io/)

---

