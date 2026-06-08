"""
Memory — LangChain memory + ChromaDB long-term store.

Short-term:  ConversationBufferMemory  (current session)
Long-term:   Chroma vectorstore via langchain-chroma  (past builds + preferences)
"""

import os
from datetime import datetime

from langchain.memory import ConversationBufferMemory
from langchain_chroma import Chroma
from langchain_anthropic import ChatAnthropic
from langchain_community.embeddings import FakeEmbeddings

# ── Short-term: LangChain session memory ────────────────────────────────
session_memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True,
)


def remember_session(role: str, content: str):
    if role == "user":
        session_memory.chat_memory.add_user_message(content)
    else:
        session_memory.chat_memory.add_ai_message(content)


def get_session_messages() -> list:
    return session_memory.chat_memory.messages


def clear_session():
    session_memory.clear()


# ── Long-term: Chroma vectorstore ────────────────────────────────────────
# FakeEmbeddings used so no separate embedding API key is needed.
# Swap for OpenAIEmbeddings / BedrockEmbeddings if you want semantic search.
_embeddings = FakeEmbeddings(size=512)

_build_store = Chroma(
    collection_name="pc_builds",
    embedding_function=_embeddings,
    persist_directory="./chroma_db",
)

_pref_store = Chroma(
    collection_name="user_preferences",
    embedding_function=_embeddings,
    persist_directory="./chroma_db",
)


def save_build(user_input: str, use_cases: list, budget: int, total: int, selections: dict):
    parts_summary = ", ".join(
        f"{cat}: {p.get('brand','')} {p.get('name','')}"
        for cat, p in selections.items()
    )
    doc = (
        f"Build for: {user_input} | Use cases: {', '.join(use_cases)} | "
        f"Budget: ${budget} | Total: ${total} | Parts: {parts_summary}"
    )
    _build_store.add_texts(
        texts=[doc],
        metadatas=[{
            "use_cases": ", ".join(use_cases),
            "budget": str(budget),
            "total": str(total),
            "timestamp": datetime.now().isoformat(),
        }],
        ids=[f"build_{datetime.now().strftime('%Y%m%d%H%M%S%f')}"],
    )


def save_preference(user_input: str, use_cases: list, budget: int):
    _pref_store.add_texts(
        texts=[f"User searched: {user_input}, use cases: {', '.join(use_cases)}, budget: ${budget}"],
        metadatas=[{
            "use_cases": ", ".join(use_cases),
            "budget": str(budget),
            "timestamp": datetime.now().isoformat(),
        }],
        ids=[f"pref_{datetime.now().strftime('%Y%m%d%H%M%S%f')}"],
    )


def get_relevant_preferences(query: str, n: int = 3) -> str:
    try:
        docs = _pref_store.similarity_search(query, k=n)
        if docs:
            return "User's past build preferences:\n" + "\n".join(f"- {d.page_content}" for d in docs)
    except Exception:
        pass
    return ""


def get_similar_builds(query: str, n: int = 2) -> str:
    try:
        docs = _build_store.similarity_search(query, k=n)
        if docs:
            return "Similar past builds:\n" + "\n".join(f"- {d.page_content}" for d in docs)
    except Exception:
        pass
    return ""