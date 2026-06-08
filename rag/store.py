"""
RAG Store — ChromaDB vector storage for PC build reports.
Enables Agent 3 to retrieve context from past similar builds.
"""

import chromadb
from datetime import datetime

_client = chromadb.PersistentClient(path="./chroma_db")
_builds_col = _client.get_or_create_collection("build_reports")


def store_build(query: str, report: str):
    """Store a build report with its query as the document."""
    doc_id = f"report_{datetime.now().strftime('%Y%m%d%H%M%S%f')}"
    # Store first 1500 chars of report as the searchable document
    _builds_col.add(
        documents=[f"Query: {query}\n\nReport summary: {report[:1200]}"],
        metadatas=[{"query": query[:200], "timestamp": datetime.now().isoformat()}],
        ids=[doc_id],
    )


def retrieve_relevant(query: str, n: int = 3) -> str:
    """Retrieve relevant past build reports for context."""
    try:
        results = _builds_col.query(query_texts=[query], n_results=n)
        if results["documents"] and results["documents"][0]:
            docs = results["documents"][0]
            return "\n---\n".join(docs[:n])
    except Exception:
        pass
    return ""
