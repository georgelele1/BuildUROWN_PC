"""
Tool: budget_optimizer
Agent 3 uses this when the build total exceeds the user's budget.
Plain functions — no @tool decorator.
"""

import logging
from database.products import get_candidates, search, is_loaded

logger = logging.getLogger("tools.budget_optimizer")

SWAP_PRIORITY = ["Case", "Fans", "Cooling", "Storage", "RAM", "PSU", "GPU", "Motherboard", "CPU"]


def find_cheaper_alternatives(
    selections: dict,
    budget: int,
    use_cases: list[str],
) -> dict:
    """Find cheaper component swaps to bring a build within budget."""
    total = sum(p.get("price", 0) for p in selections.values())
    over_by = total - budget
    if over_by <= 0:
        return {"swaps": [], "total_possible_savings": 0}

    swaps = []
    remaining_gap = over_by

    for cat in SWAP_PRIORITY:
        if remaining_gap <= 0:
            break
        current = selections.get(cat)
        if not current:
            continue

        current_price = current.get("price", 0)
        target_max = current_price - 20
        if target_max <= 0:
            continue

        cheaper = search(cat, max_price=target_max,
                         use_case=use_cases[0] if use_cases else None, limit=3)
        if not cheaper:
            cheaper = search(cat, max_price=target_max, limit=3)

        if cheaper:
            alt = cheaper[-1]
            savings = current_price - alt.price
            swaps.append({
                "category": cat,
                "current_name": f"{current.get('brand','')} {current.get('name','')}",
                "current_price": current_price,
                "alternative_id": alt.id,
                "alternative_name": f"{alt.brand} {alt.name}",
                "alternative_price": alt.price,
                "savings": savings,
                "impact": _impact_label(cat, savings),
                "recommended": savings >= 50,
            })
            remaining_gap -= savings

    return {
        "swaps": swaps,
        "total_possible_savings": sum(s["savings"] for s in swaps),
    }


def calculate_build_total(selections: dict) -> dict:
    """Calculate the total cost and per-category breakdown of a build."""
    total = sum(p.get("price", 0) for p in selections.values())
    breakdown = {
        cat: {
            "price": p.get("price", 0),
            "pct": round(p.get("price", 0) / total * 100) if total else 0,
        }
        for cat, p in selections.items()
    }
    return {"total": total, "breakdown": breakdown}


def _impact_label(category: str, savings: int) -> str:
    if category in {"CPU", "GPU"}:
        return f"Noticeable performance drop (~{savings // 10}%)" if savings > 100 else "Minimal impact"
    if category in {"RAM", "Motherboard", "Storage", "Cooling"}:
        return "Minor impact on build quality"
    return "Cosmetic or negligible impact"