"""
Tool: product_search
Agent 1 uses this to query the product database by category and budget.
Plain functions — no @tool decorator needed since agents call them directly.
"""

import logging
from database.products import get_candidates, is_loaded, get_db_stats

logger = logging.getLogger("tools.product_search")


def search_products(
    category: str,
    budget_share: int,
    use_cases: list[str],
    n: int = 3,
) -> list[dict]:
    """Search the product database for components in a given category and budget."""
    if not is_loaded():
        logger.warning("search_products called but database is not loaded")
        return []
    return get_candidates(category, budget_share=budget_share, use_cases=use_cases, n=n)


def get_database_status() -> dict:
    """Return a summary of the currently loaded product database."""
    stats = get_db_stats()
    return {
        "loaded": is_loaded(),
        "total_products": stats["total_products"],
        "categories_available": list(stats["categories"].keys()),
        "source": stats["loaded_from"],
    }