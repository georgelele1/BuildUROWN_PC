"""
Agent 2 — Product Image Collector

New behavior:
- Use product_url first.
- Only use generated search query as fallback.
- Works with both:
  1. components = {"CPU": [product, product]}
  2. selections = {"CPU": product, "GPU": product}
"""

import json
import logging
from langchain_core.prompts import ChatPromptTemplate

from agent.state import PCBuilderState
from agent.harness import make_json_chain
from tools.image_finder import fetch_product_images, build_strict_image_query

logger = logging.getLogger("agents.agent2")


def _step(state: PCBuilderState, name: str, detail: str = ""):
    cb = state.get("on_step")
    if cb:
        cb(name, detail)
    return {"steps": [(name, detail)]}


def _invoke_json(system: str, human_content: str) -> dict:
    prompt = ChatPromptTemplate.from_messages([
        ("system", system),
        ("human", "{input}"),
    ])
    chain = make_json_chain(prompt)
    return chain.invoke({"input": human_content})


def _normalize_products(source: dict) -> list[dict]:
    """
    Accept either:
        {"CPU": [p1, p2], "GPU": [p1, p2]}
    or:
        {"CPU": p1, "GPU": p1}
    """

    all_products = []

    for cat, value in source.items():
        if isinstance(value, list):
            products = value
        elif isinstance(value, dict):
            products = [value]
        else:
            continue

        for p in products:
            all_products.append({
                "cat": cat,
                "id": p.get("id", f"{cat}_{len(all_products) + 1}"),
                "brand": p.get("brand", ""),
                "name": p.get("name", ""),
                "product_url": p.get("product_url", "") or p.get("url", ""),
            })

    return all_products


def fetch_images(state: PCBuilderState) -> dict:
    """
    Main Agent 2 node.
    """

    # Prefer selected final build if available.
    source = state.get("selections") or state.get("components") or {}

    all_products = _normalize_products(source)
    total = len(all_products)

    _step(state, "🖼️ Fetching images", f"Resolving images for {total} selected products...")

    if not all_products:
        return {"image_map": {}, "steps": []}

    # First create deterministic fallback queries.
    search_queries = {
        p["id"]: build_strict_image_query(p.get("brand", ""), p.get("name", ""))
        for p in all_products
    }

    # Only ask LLM to improve fallback search queries.
    # product_url is still the primary source.
    query_prompt = (
        "For each PC component, create a strict image search query.\n"
        "The query must contain exact brand and exact model name.\n"
        "Do not use vague words like best, gaming, budget, review, benchmark.\n\n"
        f"Products:\n{json.dumps(all_products, indent=2)}\n\n"
        'Return ONLY this JSON:\n{"product_id": "exact brand model official product image"}'
    )

    try:
        llm_queries = _invoke_json(
            system="You create strict product image search queries. Output only valid JSON.",
            human_content=query_prompt,
        )

        if isinstance(llm_queries, dict):
            for pid, q in llm_queries.items():
                if isinstance(q, str) and len(q.strip()) > 5:
                    search_queries[pid] = q.strip()

    except Exception as e:
        logger.debug(f"LLM query generation failed, using deterministic queries: {e}")

    _step(state, "🖼️ Loading images", "Using product_url og:image first, search fallback second...")

    image_map = fetch_product_images(all_products, search_queries)

    loaded = sum(1 for v in image_map.values() if v)
    _step(state, "🖼️ Images ready", f"{loaded}/{total} images loaded")

    return {"image_map": image_map, "steps": []}