"""
scripts/query.py

Interactive CLI for the RAG system. Accepts natural language questions, retrieves
relevant document chunks from Pinecone, and optionally generates grounded answers
using OpenAI GPT.

RUN ORDER:
    1. python scripts/setup_pinecone.py
    2. python scripts/index_documents.py
    3. python scripts/query.py              ← this script

MODES:
    RAG mode (default):
        question → embed → Pinecone search → retrieved chunks → GPT prompt → answer
        This is full Retrieval-Augmented Generation. The LLM is grounded in your
        documents, so it won't hallucinate facts not present in your data.

    Retrieval-only mode:
        question → embed → Pinecone search → print chunks (no LLM call)
        Useful for debugging retrieval quality or inspecting raw context without
        paying for a generation call. Toggle with the 'mode' command or --retrieval-only flag.

COST PER QUERY (approximate, gpt-3.5-turbo):
    Embedding the question: < $0.000001  (1 token at $0.02/1M)
    Pinecone search:        Free (serverless free tier)
    LLM generation:         ~$0.001–$0.003 per query (depends on context length)

Usage:
    python scripts/query.py                                 # interactive mode
    python scripts/query.py "What is RAG?"                  # single RAG query
    python scripts/query.py --retrieval-only "What is RAG?" # retrieval only
    python scripts/query.py --help                          # show usage
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import openai
from openai import OpenAI

from config.settings import OPENAI_API_KEY, LLM_MODEL, TOP_K_RESULTS, INDEX_NAME
from src.retriever import retrieve_relevant_chunks, prepare_context_for_llm, format_results_for_display
from src.vector_store import get_index_stats


# ---------------------------------------------------------------------------
# OpenAI client
# ---------------------------------------------------------------------------

# Module-level singleton — see embedder.py for rationale on why we initialise
# once rather than per-call.
_client = OpenAI(api_key=OPENAI_API_KEY)

# GPT-3.5-turbo pricing as of early 2024 (USD per 1K tokens).
# Kept as named constants so a price change is a one-line edit.
_INPUT_COST_PER_1K = 0.0005
_OUTPUT_COST_PER_1K = 0.0015


# ---------------------------------------------------------------------------
# LLM generation
# ---------------------------------------------------------------------------

def generate_llm_response(query: str, context: str) -> tuple:
    """
    Send a query + retrieved context to GPT and return the answer with usage stats.

    PROMPT ENGINEERING NOTES:
        System prompt — "only use information from context":
            Without this constraint, GPT will blend retrieved context with its
            training data. That sounds helpful but produces hallucinations: the
            model may confidently state facts from its training that contradict
            your documents. The constraint forces grounded answers.

        "Admit if context doesn't contain the answer":
            If retrieval fails (wrong query phrasing, missing document), a
            constrained model should say "I don't know from the provided context"
            rather than making something up. This is preferable to a confident
            wrong answer.

        temperature=0.7:
            0.0 = fully deterministic, robotic-feeling output.
            1.0 = highly creative, prone to drift from the context.
            0.7 balances natural-sounding language with factual accuracy.
            For stricter factual tasks, lower to 0.2–0.3.

        max_tokens=500:
            Caps response length to keep costs predictable and answers concise.
            Most RAG answers don't need more than 500 tokens (~375 words).
            Increase if your use case requires detailed multi-paragraph explanations.

    Args:
        query:   The user's natural language question.
        context: The retrieved chunks formatted by prepare_context_for_llm().

    Returns:
        Tuple of (answer_text: str, stats: dict).
        stats keys: 'prompt_tokens', 'completion_tokens', 'total_cost_usd'.

    Raises:
        openai.AuthenticationError: Invalid API key.
        openai.RateLimitError:      Quota exceeded.
        openai.APIError:            Any other OpenAI failure.
    """
    system_prompt = (
        "You are a helpful assistant that answers questions based on provided context.\n\n"
        "Instructions:\n"
        "- Only use information from the context provided below.\n"
        "- If the context does not contain enough information to answer, say so clearly.\n"
        "- When referencing specific information, cite the source (e.g. 'According to report.pdf...').\n"
        "- Be concise but complete. Prefer bullet points for lists."
    )

    user_prompt = (
        f"Context from knowledge base:\n"
        f"{context}\n\n"
        f"Question: {query}\n\n"
        f"Answer based on the context above:"
    )

    try:
        response = _client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ],
            temperature=0.7,
            max_tokens=500,
        )
    except openai.AuthenticationError:
        print("\n[query] OpenAI authentication failed. Check OPENAI_API_KEY in .env.")
        raise
    except openai.RateLimitError:
        print("\n[query] OpenAI rate limit exceeded. Wait 60 s and try again.")
        raise
    except openai.APIError as e:
        print(f"\n[query] OpenAI API error: {e}")
        raise

    answer = response.choices[0].message.content.strip()
    usage = response.usage

    # Cost formula:
    #   cost = (tokens / 1000) * rate_per_1k
    # We calculate input and output separately because they have different rates.
    input_cost  = (usage.prompt_tokens     / 1000) * _INPUT_COST_PER_1K
    output_cost = (usage.completion_tokens / 1000) * _OUTPUT_COST_PER_1K

    stats = {
        "prompt_tokens":     usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_cost_usd":    input_cost + output_cost,
    }

    return answer, stats


# ---------------------------------------------------------------------------
# Query modes
# ---------------------------------------------------------------------------

def query_with_rag(
    query: str,
    top_k: int = TOP_K_RESULTS,
    show_sources: bool = True,
) -> float:
    """
    Full RAG pipeline: retrieve relevant chunks → generate a grounded LLM answer.

    WHY RAG instead of asking GPT directly:
        GPT's training data has a knowledge cutoff and doesn't include your private
        documents. Feeding retrieved chunks as context grounds the answer in your
        actual data, dramatically reducing hallucination for domain-specific questions.

    WHY we limit context to top_k chunks (not all indexed chunks):
        LLM context windows are finite, and more context is not always better:
          (a) Cost: you pay per input token, so padding the prompt with loosely
              related chunks raises cost without improving the answer.
          (b) "Lost in the middle": research shows LLMs under-attend to information
              in the middle of long prompts. Fewer, more relevant chunks often produce
              better answers than many chunks.

    Args:
        query:        The user's natural language question.
        top_k:        Number of chunks to retrieve and include as context.
        show_sources: Whether to print source citations after the answer.

    Returns:
        The LLM query cost in USD (for accumulation in interactive_mode).
        Returns 0.0 if retrieval found nothing or an error occurred.
    """
    print("\nSearching knowledge base ...")
    results = retrieve_relevant_chunks(query, top_k=top_k)

    if not results:
        print(
            "\nNo relevant information found in the knowledge base.\n"
            "  Suggestions:\n"
            "    • Rephrase your question with different keywords.\n"
            "    • Check that documents were indexed: python scripts/index_documents.py\n"
            "    • Lower TOP_K_RESULTS in .env if the index is small."
        )
        return 0.0

    # Format chunks into a single context string for the LLM prompt.
    # prepare_context_for_llm() includes [Source: file.pdf, Chunk N] tags so the
    # LLM can cite sources in its answer without needing access to metadata directly.
    context = prepare_context_for_llm(results)

    print("Generating answer ...")
    try:
        answer, llm_stats = generate_llm_response(query, context)
    except Exception:
        return 0.0

    # --- Display answer ---
    print(f"\n{'=' * 52}")
    print("  ANSWER")
    print(f"{'=' * 52}")
    print(f"\n{answer}\n")

    # --- Display sources ---
    if show_sources and results:
        print(f"{'─' * 52}")
        print("  SOURCES")
        print(f"{'─' * 52}")
        # Show up to 3 sources — more than that clutters the output without adding
        # much value for the user trying to verify the answer.
        for i, result in enumerate(results[:3], start=1):
            meta   = result.get("metadata", {})
            source = meta.get("source", "unknown")
            chunk  = meta.get("chunk_index", "?")
            score  = result.get("score", 0.0)
            print(f"  {i}. {source}  (chunk {chunk}, similarity {score:.3f})")
        print("\n  Tip: review sources above to verify answer accuracy.")

    # --- Display cost ---
    print(f"{'─' * 52}")
    print("  COST")
    print(f"{'─' * 52}")
    print(f"  Retrieval:  free  (Pinecone serverless)")
    print(f"  LLM:        ${llm_stats['total_cost_usd']:.5f} USD")
    print(f"  Tokens:     {llm_stats['prompt_tokens']} in / {llm_stats['completion_tokens']} out")
    print(f"{'=' * 52}\n")

    return llm_stats["total_cost_usd"]


def query_retrieval_only(query: str, top_k: int = TOP_K_RESULTS) -> None:
    """
    Retrieval-only mode: find and display relevant chunks without calling the LLM.

    WHEN to use this instead of full RAG:
        - Debugging: scores look wrong, sources seem irrelevant → inspect raw retrieval.
        - Cost control: you want to see the source text but not pay for generation.
        - Fact lookup: the answer is directly in a chunk and doesn't need synthesis.

    The displayed similarity scores are the most useful diagnostic tool:
        > 0.85  The chunk is almost certainly relevant.
        0.65–0.85  Probably relevant — check the text.
        < 0.65  Likely not relevant; consider adjusting the query or chunk size.

    Args:
        query: The user's natural language question.
        top_k: Number of chunks to retrieve and display.
    """
    print("\nSearching knowledge base (retrieval only — no LLM) ...")
    results = retrieve_relevant_chunks(query, top_k=top_k)
    formatted = format_results_for_display(results)
    print(f"\n{formatted}")
    print("\nTip: switch to RAG mode for a natural-language answer synthesised from these chunks.")


# ---------------------------------------------------------------------------
# Interactive loop
# ---------------------------------------------------------------------------

def interactive_mode() -> None:
    """
    Start the interactive CLI loop — the main user-facing experience.

    Supports in-loop commands so the user doesn't have to re-launch the script:
        quit / exit  — exit the loop and print a session cost summary
        stats        — show live Pinecone index statistics
        mode         — toggle between 'rag' and 'retrieval' modes
        help         — print available commands
        <any text>   — treat as a question and process it

    The loop catches per-query errors (API timeouts, unexpected responses) and
    continues rather than exiting, so one bad query doesn't kill the session.
    """
    print(f"\n{'=' * 52}")
    print("  RAG System — Interactive Query Mode")
    print(f"{'=' * 52}")
    print(f"  Index:     {INDEX_NAME}")
    print(f"  LLM:       {LLM_MODEL}")
    print(f"  Top-K:     {TOP_K_RESULTS}")
    print(
        "\n  Commands:\n"
        "    quit / exit  — exit\n"
        "    stats        — show index statistics\n"
        "    mode         — toggle RAG / retrieval-only\n"
        "    help         — show this message\n"
        "\n  Ask any question about your indexed documents."
    )

    current_mode = "rag"
    session_cost = 0.0

    while True:
        mode_label = "RAG" if current_mode == "rag" else "Retrieval"
        try:
            raw = input(f"\n[{mode_label}] Your question: ").strip()
        except (KeyboardInterrupt, EOFError):
            # Ctrl+C or piped input ending — exit cleanly.
            break

        command = raw.lower()

        if not raw:
            print("  (empty input — type a question or 'help' for commands)")
            continue

        if command in ("quit", "exit"):
            break

        if command == "help":
            print(
                "\n  Commands:\n"
                "    quit / exit  — exit\n"
                "    stats        — show index statistics\n"
                "    mode         — toggle RAG / retrieval-only\n"
                "    help         — show this message"
            )
            continue

        if command == "stats":
            try:
                get_index_stats(INDEX_NAME)
            except Exception as e:
                print(f"  Could not retrieve stats: {e}")
            continue

        if command == "mode":
            # Toggle between the two modes without restarting the script.
            current_mode = "retrieval" if current_mode == "rag" else "rag"
            label = "RAG (retrieve + generate)" if current_mode == "rag" else "Retrieval-only (no LLM)"
            print(f"  Switched to: {label}")
            continue

        # --- Process as a question ---
        try:
            if current_mode == "rag":
                cost = query_with_rag(raw)
                session_cost += cost
            else:
                query_retrieval_only(raw)
        except KeyboardInterrupt:
            # Ctrl+C during a query (e.g. while waiting for the LLM) should
            # abort that query and return to the prompt, not exit the session.
            print("\n  Query interrupted — back to prompt.")
        except Exception as e:
            print(f"\n  Error processing query: {e}")
            print("  The session is still active — try a different question.")

    # Session summary printed on exit.
    print(f"\n{'─' * 52}")
    print(f"  Session ended.")
    if session_cost > 0:
        print(f"  Total LLM cost this session: ${session_cost:.5f} USD")
    print(f"{'─' * 52}\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _print_usage() -> None:
    """Print CLI usage instructions."""
    print(
        "\nUsage:\n"
        "  python scripts/query.py                             # interactive mode\n"
        "  python scripts/query.py \"Your question here\"        # single RAG query\n"
        "  python scripts/query.py --retrieval-only \"question\" # retrieval only\n"
        "  python scripts/query.py --help                      # show this message\n"
    )


def main() -> None:
    """
    Parse command-line arguments and dispatch to the appropriate query mode.

    Always performs a pre-flight check against the Pinecone index: if the index
    is empty the user almost certainly forgot to run index_documents.py, and it
    is better to tell them now than to let retrieval silently return zero results.
    """
    # --- Pre-flight: verify index is populated ---
    # An empty index is the most common first-run mistake. Catching it here with
    # a clear message saves the user from confusion when every query returns nothing.
    try:
        stats = get_index_stats(INDEX_NAME)
        vector_count = stats.get("total_vector_count", 0)
    except Exception as e:
        print(
            f"\n[ERROR] Could not reach Pinecone index '{INDEX_NAME}': {e}\n"
            f"  Have you run:  python scripts/setup_pinecone.py ?"
        )
        sys.exit(1)

    if vector_count == 0:
        print(
            f"\n[ERROR] Pinecone index '{INDEX_NAME}' is empty ({vector_count} vectors).\n"
            f"  Index documents first:\n"
            f"    1. Add files to:  data/raw/\n"
            f"    2. Run:           python scripts/index_documents.py"
        )
        sys.exit(1)

    print(f"\n[query] Index '{INDEX_NAME}' has {vector_count:,} vectors — ready to query.")

    # --- Argument dispatch ---
    args = sys.argv[1:]

    if not args:
        interactive_mode()
        return

    if args[0] in ("--help", "-h"):
        _print_usage()
        return

    if args[0] == "--retrieval-only":
        if len(args) < 2:
            print("\n[ERROR] --retrieval-only requires a question argument.")
            _print_usage()
            sys.exit(1)
        question = " ".join(args[1:])
        query_retrieval_only(question)
        return

    # Any other argument(s) are treated as a question for full RAG.
    question = " ".join(args)
    query_with_rag(question)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nGoodbye!")
        sys.exit(0)
    except Exception as e:
        print(f"\n\nUnexpected error: {e}")
        print(
            "\nTroubleshooting:\n"
            "  1. Verify OPENAI_API_KEY and PINECONE_API_KEY in .env\n"
            "  2. Confirm the index has documents: python scripts/index_documents.py\n"
            "  3. Confirm the index exists: python scripts/setup_pinecone.py"
        )
        sys.exit(1)