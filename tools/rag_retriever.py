"""
Tool: rag_retriever
Agents use this to retrieve and store context in ChromaDB.
Plain functions — no @tool decorator.
"""

import logging
from rag.store import store_build, retrieve_relevant

logger = logging.getLogger("tools.rag_retriever")


def retrieve_similar_builds(query: str, n: int = 2) -> str:
    """Retrieve summaries of past similar PC builds from the vector store."""
    result = retrieve_relevant(query, n=n)
    return result or ""


def save_build_to_rag(query: str, report: str) -> str:
    """Persist a completed build report to the vector store."""
    try:
        store_build(query, report)
        return f"Build saved to RAG store ({len(report)} chars)"
    except Exception as e:
        logger.error(f"RAG save failed: {e}")
        return f"RAG save failed: {e}"