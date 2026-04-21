"""
src/document_loader.py

Reads source files from disk and returns their raw text plus metadata.
Supports .txt, .md, .pdf, and .json file formats.

This module is intentionally kept narrow in scope: it only reads bytes and
returns strings. No chunking, no embedding — those happen in downstream modules.
Keeping loading separate means we can swap in a new file format (e.g. .docx)
without touching any other part of the pipeline.
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple

from PyPDF2 import PdfReader


# File extensions this module knows how to handle.
# Any file not in this set is silently skipped by load_documents_from_directory().
SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".json"}


# ---------------------------------------------------------------------------
# Per-format loaders
# ---------------------------------------------------------------------------

def load_text_file(file_path: str) -> str:
    """
    Load a plain text or Markdown file and return its full content as a string.

    .txt and .md are treated identically here — both are plain text. The Markdown
    syntax (headers, bold, etc.) is left in place because embedding models
    understand it and it provides useful structural signal (e.g. a heading
    preceding a paragraph gives context that "##" introduces a new topic).

    Args:
        file_path: Path to the .txt or .md file.

    Returns:
        Full file content as a single string, with original line endings preserved.

    Raises:
        FileNotFoundError: If the path does not exist.
        IOError: If the file cannot be opened for reasons other than encoding.
    """
    # We use 'replace' for encoding errors rather than 'strict' (the default)
    # so that a single corrupted character doesn't abort loading an otherwise
    # clean document. The replacement character (U+FFFD) is harmless in embeddings.
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def load_pdf_file(file_path: str) -> str:
    """
    Extract text from all pages of a PDF and return it as a single string.

    PyPDF2 processes PDFs page-by-page, so we iterate and concatenate.
    Pages are joined with a double newline to mimic natural paragraph breaks
    between pages — a single newline risks merging the last sentence of one
    page with the first of the next, which confuses the chunker.

    Limitation: PyPDF2 cannot extract text from scanned PDFs (image-based).
    For scanned documents you would need an OCR step (e.g. pytesseract) before
    this function — out of scope for this learning project.

    Args:
        file_path: Path to the .pdf file.

    Returns:
        All extracted page text joined with double newlines.

    Raises:
        FileNotFoundError: If the path does not exist.
        PyPDF2.errors.PdfReadError: If the file is encrypted or structurally corrupt.
    """
    # Open in binary mode — PDFs are not plain text and must be read as bytes.
    with open(file_path, "rb") as f:
        reader = PdfReader(f)

        # Iterate over every page and extract its text.
        # page.extract_text() can return None for image-only pages, so we
        # guard with `or ""` to avoid joining None values into the output string.
        pages_text = [
            page.extract_text() or ""
            for page in reader.pages
        ]

    # Double newline between pages preserves document structure and prevents
    # sentences from adjacent pages being merged into a single run-on sentence.
    return "\n\n".join(pages_text)


def load_json_file(file_path: str) -> str:
    """
    Load a JSON file and convert it to a formatted string for embedding.

    We stringify rather than returning a Python dict because every downstream
    module (chunker, embedder) expects plain text. json.dumps with indent=2
    produces readable key-value pairs that embedding models handle well —
    better than a compact single-line blob where keys and values run together.

    Example output for {"name": "Alice", "role": "engineer"}:
        {
          "name": "Alice",
          "role": "engineer"
        }

    Args:
        file_path: Path to the .json file.

    Returns:
        Pretty-printed JSON as a string.

    Raises:
        FileNotFoundError: If the path does not exist.
        json.JSONDecodeError: If the file is not valid JSON.
    """
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        data = json.load(f)

    # indent=2 keeps the output compact enough for reasonable chunk sizes
    # while still being human-readable if we need to debug what was embedded.
    return json.dumps(data, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Main dispatch function
# ---------------------------------------------------------------------------

def load_document(file_path: str) -> Tuple[str, Dict[str, str]]:
    """
    Load a single document and return its text content plus metadata.

    This function is the single dispatch point: it inspects the file extension
    and calls the appropriate format-specific loader. All callers (including
    load_documents_from_directory) go through here so that extension-to-loader
    mapping is defined in exactly one place.

    WHY we return metadata alongside content:
        Raw text alone loses provenance. Once a document is chunked into 50
        pieces, we need to know which source file each chunk came from so that:
          (a) The LLM answer can cite its source ("from my_policy.pdf …").
          (b) We can construct unique Pinecone vector IDs (e.g. "my_policy_pdf_chunk_3").
          (c) We can debug retrieval misses by tracing back to the original file.
        Carrying metadata from load time (rather than reconstructing it later)
        is simpler and less error-prone.

    Args:
        file_path: Absolute or relative path to the document.

    Returns:
        A tuple of:
          - content (str): The full extracted text of the document.
          - metadata (dict): Keys: 'filename', 'file_type', 'file_size_kb', 'file_path'.

    Raises:
        FileNotFoundError: If the path does not exist.
        ValueError: If the file extension is not in SUPPORTED_EXTENSIONS.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Document not found: {file_path}")

    extension = path.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{extension}' for file: {path.name}\n"
            f"Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    # Dispatch to the correct loader based on file extension.
    if extension in (".txt", ".md"):
        content = load_text_file(file_path)
    elif extension == ".pdf":
        content = load_pdf_file(file_path)
    elif extension == ".json":
        content = load_json_file(file_path)

    # Collect metadata now, while we still have the Path object in scope.
    # file_size is rounded to 2 decimal places — enough precision for progress
    # messages without cluttering the output with many decimal digits.
    metadata: Dict[str, str] = {
        "filename":     path.name,
        "file_type":    extension.lstrip("."),          # "pdf", not ".pdf"
        "file_size_kb": str(round(path.stat().st_size / 1024, 2)),
        "file_path":    str(path),
    }

    return content, metadata


# ---------------------------------------------------------------------------
# Batch loader
# ---------------------------------------------------------------------------

def load_documents_from_directory(
    directory_path: str,
) -> List[Tuple[str, Dict[str, str]]]:
    """
    Load all supported documents from a directory and return them as a list.

    This is the primary entry point for the indexing pipeline. It discovers
    every supported file in the given directory (non-recursively), loads each
    one, and collects the results. Files that fail to load are reported and
    skipped rather than aborting the entire batch — one corrupt PDF should not
    prevent the other 99 documents from being indexed.

    Non-recursive by design: placing files in sub-directories is a signal that
    they may be organised differently (e.g. by date or category) and the caller
    should decide whether to descend into them.

    Args:
        directory_path: Path to the folder containing source documents.

    Returns:
        List of (content, metadata) tuples for every file that loaded successfully.
        Order matches the filesystem listing order (typically alphabetical).

    Raises:
        FileNotFoundError: If directory_path does not exist.
        NotADirectoryError: If directory_path points to a file, not a directory.
    """
    directory = Path(directory_path)

    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory_path}")

    if not directory.is_dir():
        raise NotADirectoryError(f"Path is not a directory: {directory_path}")

    # Gather all files in the directory (one level deep, no recursion).
    # We filter to supported extensions immediately to avoid attempting to
    # load .DS_Store, .gitkeep, or other incidental files.
    candidate_files = sorted([
        f for f in directory.iterdir()
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
    ])

    if not candidate_files:
        print(f"[document_loader] No supported files found in: {directory_path}")
        print(f"  Supported extensions: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")
        return []

    print(f"[document_loader] Found {len(candidate_files)} file(s) in '{directory_path}'")

    documents: List[Tuple[str, Dict[str, str]]] = []

    for file_path in candidate_files:
        print(f"  Loading: {file_path.name} ...", end=" ")

        try:
            content, metadata = load_document(str(file_path))

            # Skip files that loaded but contained no extractable text.
            # An empty string is valid Python but useless as a RAG document —
            # embedding an empty string wastes an API call and pollutes the index.
            if not content.strip():
                print(f"SKIPPED (no extractable text)")
                continue

            documents.append((content, metadata))
            print(f"OK ({metadata['file_size_kb']} KB, {len(content):,} chars)")

        except Exception as e:
            # Catch-all so one bad file cannot abort the batch.
            # We print the error (not raise it) so the operator knows which
            # file failed and why, then continue with the remaining files.
            print(f"FAILED")
            print(f"    Error loading '{file_path.name}': {e}")

    print(
        f"[document_loader] Loaded {len(documents)}/{len(candidate_files)} "
        f"document(s) successfully."
    )

    return documents
