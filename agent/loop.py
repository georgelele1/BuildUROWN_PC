"""
Agent Loop — LangGraph graph assembler.

This file only wires the graph. All node logic lives in agents/:

  agents/agent1_intent.py        parse_intent, budget_floor_check, generate_components
  agents/agent2_images.py        fetch_images
  agents/agent3_compatibility.py check_compatibility, fix_conflicts,
                                  check_budget_overage, find_alternatives,
                                  generate_report, generate_meta
  agents/agent4_evaluator.py     evaluate_report
  agents/agent5_accessories.py   run_accessory_agent  (standalone, not in graph)

Graph:
  parse_intent
    -> budget_floor_check
    -> generate_components
    -> fetch_images
    -> check_compatibility
    -> [fix_conflicts?]        conditional: only if incompatible
    -> check_budget_overage
    -> [find_alternatives?]    conditional: only if over budget
    -> generate_report
    -> generate_meta
    -> evaluate_report
    -> END
"""

import json
import logging
from typing import Callable, Generator

from langgraph.graph import StateGraph, END

from agent.state import PCBuilderState, empty_state

# ── Import nodes from agent files ──────────────────────────────────────
from agents.agent1_intent import (
    parse_intent,
    budget_floor_check,
    generate_components,
)
from agents.agent2_images import fetch_images
from agents.agent3_compatibility import (
    check_compatibility,
    fix_conflicts,
    check_budget_overage,
    find_alternatives,
    generate_report,
    generate_meta,
)
from agents.agent4_evaluator import evaluate_report
from agents.agent5_accessories import run_accessory_agent   # re-exported for main.py

logger = logging.getLogger("agent.loop")


# ── Conditional edge routing ────────────────────────────────────────────

def _route_compatibility(state: PCBuilderState) -> str:
    compat = state.get("compatibility", {})
    if not compat.get("compatible", True) and compat.get("conflicts"):
        return "fix_conflicts"
    return "check_budget_overage"


def _route_budget(state: PCBuilderState) -> str:
    total = sum(p.get("price", 0) for p in state.get("selections", {}).values())
    budget = state.get("intent", {}).get("budget", 1500)
    return "find_alternatives" if total > budget else "generate_report"


# ── Compile the LangGraph ───────────────────────────────────────────────

def _build_graph() -> StateGraph:
    g = StateGraph(PCBuilderState)

    g.add_node("parse_intent",         parse_intent)
    g.add_node("budget_floor_check",   budget_floor_check)
    g.add_node("generate_components",  generate_components)
    g.add_node("fetch_images",         fetch_images)
    g.add_node("check_compatibility",  check_compatibility)
    g.add_node("fix_conflicts",        fix_conflicts)
    g.add_node("check_budget_overage", check_budget_overage)
    g.add_node("find_alternatives",    find_alternatives)
    g.add_node("generate_report",      generate_report)
    g.add_node("generate_meta",        generate_meta)
    g.add_node("evaluate_report",      evaluate_report)

    g.set_entry_point("parse_intent")
    g.add_edge("parse_intent",        "budget_floor_check")
    g.add_edge("budget_floor_check",  "generate_components")
    g.add_edge("generate_components", "fetch_images")
    g.add_edge("fetch_images",        "check_compatibility")

    g.add_conditional_edges(
        "check_compatibility",
        _route_compatibility,
        {"fix_conflicts": "fix_conflicts", "check_budget_overage": "check_budget_overage"},
    )
    g.add_edge("fix_conflicts",       "check_budget_overage")

    g.add_conditional_edges(
        "check_budget_overage",
        _route_budget,
        {"find_alternatives": "find_alternatives", "generate_report": "generate_report"},
    )
    g.add_edge("find_alternatives",   "generate_report")
    g.add_edge("generate_report",     "generate_meta")
    g.add_edge("generate_meta",       "evaluate_report")
    g.add_edge("evaluate_report",     END)

    return g.compile()


pc_builder_graph = _build_graph()


# ── Public runner functions (called by main.py) ─────────────────────────

def run_agent1(user_input: str, on_step: Callable = None) -> dict:
    """
    Runs Agent 1 only: parse_intent -> budget_floor_check -> generate_components.
    Returns components for the candidate selection grid.
    Does NOT fetch images — that happens in run_agent2 after the user selects.
    """
    state = empty_state(user_input=user_input, on_step=on_step)

    for node_fn in [parse_intent, budget_floor_check, generate_components]:
        updates = node_fn(state)
        state.update(updates)

    return {
        "intent":         state["intent"],
        "components":     state["components"],
        "budget_warning": state["budget_warning"],
    }


def run_agent2(selections: dict, on_step: Callable = None) -> dict:
    """
    Agent 2: fetch images only for the user's confirmed selections (9 products).
    Called after the user has picked one option per category.
    Much faster than fetching all 27 candidates.
    """
    # Build a components dict with only the selected products (one per category)
    single_product_components = {cat: [prod] for cat, prod in selections.items()}
    state = empty_state(on_step=on_step)
    state["components"] = single_product_components
    updates = fetch_images(state)
    return updates.get("image_map", {})


def run_agent3(
    user_input: str,
    intent: dict,
    selections: dict,
    on_step: Callable = None,
) -> Generator[str, None, None]:
    """
    Runs Agent 3 (compatibility, budget, report, meta) + Agent 4 (eval).
    Yields streaming report chunks, then __BUILD_META_JSON__ marker.
    """
    state = empty_state(user_input=user_input, on_step=on_step)
    state["intent"] = intent
    state["selections"] = dict(selections)

    # Compatibility
    state.update(check_compatibility(state))
    if _route_compatibility(state) == "fix_conflicts":
        state.update(fix_conflicts(state))
        if on_step:
            on_step("__SELECTIONS__", json.dumps(state["selections"]))

    # Budget
    state.update(check_budget_overage(state))
    if _route_budget(state) == "find_alternatives":
        state.update(find_alternatives(state))

    # Report (streaming via on_step callback)
    state.update(generate_report(state))
    yield state["report_text"]

    # Meta
    state.update(generate_meta(state))
    yield f"\n\n__BUILD_META_JSON__{json.dumps(state['build_meta'])}__END__"

    # Evaluation
    state.update(evaluate_report(state))
    if state.get("eval_scores") and on_step:
        on_step("__EVAL__", json.dumps(state["eval_scores"]))