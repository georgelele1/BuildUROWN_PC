"""
Agent 1 — Intent Parser + Component Generator

Nodes:
  parse_intent        — NLP parse of user request → structured intent JSON
  budget_floor_check  — warns if budget < minimum viable
  generate_components — queries product DB (tool) → LLM ranks results

Tools used:
  tools.product_search.search_products
  tools.product_search.get_database_status
"""

import json
import logging
from langchain_core.prompts import ChatPromptTemplate

from agent.state import PCBuilderState
from agent.harness import make_json_chain
from agent.prompt import MIN_VIABLE_BUDGET, build_intent_prompt, build_candidates_prompt
from agent.memory import remember_session, get_relevant_preferences, get_similar_builds, save_preference
from tools.product_search import search_products, get_database_status
from tools.web_search import search_pc_components, search_single_category

logger = logging.getLogger("agents.agent1")

CATEGORIES = ["CPU", "GPU", "Motherboard", "RAM", "Storage", "PSU", "Case", "Cooling", "Fans"]

# Budget allocation ratios per use case
ALLOC = {
    "ai_ml":   {"CPU":0.15,"GPU":0.40,"Motherboard":0.08,"RAM":0.12,
                "Storage":0.08,"PSU":0.08,"Case":0.04,"Cooling":0.04,"Fans":0.01},
    "gaming":  {"CPU":0.18,"GPU":0.38,"Motherboard":0.10,"RAM":0.08,
                "Storage":0.07,"PSU":0.08,"Case":0.07,"Cooling":0.03,"Fans":0.01},
    "editing": {"CPU":0.22,"GPU":0.30,"Motherboard":0.10,"RAM":0.14,
                "Storage":0.10,"PSU":0.07,"Case":0.04,"Cooling":0.02,"Fans":0.01},
    "default": {"CPU":0.20,"GPU":0.22,"Motherboard":0.12,"RAM":0.10,
                "Storage":0.10,"PSU":0.10,"Case":0.09,"Cooling":0.05,"Fans":0.02},
}


def _step(state: PCBuilderState, name: str, detail: str = ""):
    cb = state.get("on_step")
    if cb:
        cb(name, detail)
    return {"steps": [(name, detail)]}


def _invoke_json(system: str, human_content: str,
                 required_keys: list[str] = None, max_tokens: int = 3000) -> dict:
    prompt = ChatPromptTemplate.from_messages([("system", system), ("human", "{input}")])
    chain = make_json_chain(prompt, required_keys=required_keys)
    return chain.invoke({"input": human_content})


# ── Node: parse_intent ──────────────────────────────────────────────────

def parse_intent(state: PCBuilderState) -> dict:
    user_input = state["user_input"]
    _step(state, "🔍 Parsing intent", f'Understanding: "{user_input}"')

    past_prefs = get_relevant_preferences(user_input)
    past_builds = get_similar_builds(user_input)
    memory_ctx = "\n".join(filter(None, [past_prefs, past_builds]))
    enriched = f"{user_input}\n\n{memory_ctx}" if memory_ctx else user_input

    try:
        intent = _invoke_json(
            system="You are a PC building expert. Output ONLY valid JSON, no other text.",
            human_content=build_intent_prompt(enriched),
            required_keys=["budget", "use_cases"],
        )
    except Exception:
        intent = {"use_cases": ["General"], "budget": 1500, "budget_currency": "USD",
                  "priorities": [], "tier": "Mid-range", "form_factor": "ATX",
                  "resolution_target": "1080p", "is_ai_ml": False}

    budget = intent.get("budget", 1500)
    use_cases = intent.get("use_cases", ["General"])

    if not use_cases or use_cases == ["General"]:
        intent["use_cases"] = ["General productivity"]

    _step(state, "🔍 Intent parsed", f"Use cases: {', '.join(use_cases)} | Budget: ${budget:,}")
    remember_session("user", user_input)

    if intent.get("is_ai_ml"):
        _step(state, "🧠 AI/ML mode", "Prioritizing GPU VRAM, RAM capacity, PSU sizing")
    if "Gaming" in intent.get("use_cases", []):
        _step(state, "🎮 Gaming mode", "Balancing CPU/GPU for target resolution")

    return {"intent": intent, "steps": []}


# ── Node: budget_floor_check ────────────────────────────────────────────

def budget_floor_check(state: PCBuilderState) -> dict:
    budget = state["intent"].get("budget", 1500)
    warning = None
    if budget < MIN_VIABLE_BUDGET:
        warning = {
            "min_budget": MIN_VIABLE_BUDGET,
            "message": (f"${budget:,} is below the minimum for a functional build "
                        f"(${MIN_VIABLE_BUDGET:,} minimum). Generating best effort."),
        }
        _step(state, "⚠️ Budget warning", f"${budget:,} below minimum ${MIN_VIABLE_BUDGET:,}")
    return {"budget_warning": warning, "steps": []}


# ── Node: generate_components ───────────────────────────────────────────

def generate_components(state: PCBuilderState) -> dict:
    intent = state["intent"]
    user_input = state["user_input"]
    budget = intent.get("budget", 1500)
    use_cases = intent.get("use_cases", ["General"])
    is_ai_ml = intent.get("is_ai_ml", False)

    _step(state, "⚙️ Querying product database",
          f"Retrieving real components for ${budget:,} budget...")

    # Pick allocation ratios
    if is_ai_ml:
        alloc = ALLOC["ai_ml"]
    elif "Gaming" in use_cases:
        alloc = ALLOC["gaming"]
    elif any(u in use_cases for u in ["Video Editing", "3D/CAD"]):
        alloc = ALLOC["editing"]
    else:
        alloc = ALLOC["default"]

    # Check if product DB is loaded
    db_status = get_database_status()
    db_loaded = db_status.get("loaded", False)

    components = {}

    if db_loaded:
        # ── Path A: pull candidates from product DB, then LLM ranks them ──
        _step(state, "⚙️ Querying product database", f"Finding components for ${budget:,}...")
        for cat in CATEGORIES:
            share = int(budget * alloc.get(cat, 0.10))
            candidates = search_products(category=cat, budget_share=share, use_cases=use_cases, n=3)
            components[cat] = candidates if candidates else []

        # LLM ranking pass — mark best value, add why_selected
        try:
            ranking_prompt = (
                f"User wants: {user_input}\nUse cases: {', '.join(use_cases)} | Budget: ${budget:,}\n\n"
                "For each category below, mark the single BEST option as recommended:true "
                "and add a one-sentence why_selected field. "
                "Return the SAME JSON structure with only those two fields changed.\n\n"
                + json.dumps({"components": components}, ensure_ascii=False)
            )
            ranked = _invoke_json(
                system="PC building expert. Output ONLY the same JSON structure passed to you, with recommended and why_selected fields updated. No other changes.",
                human_content=ranking_prompt,
                required_keys=["components"],
                max_tokens=3000,
            )
            components = ranked.get("components", components)
        except Exception as e:
            logger.warning(f"LLM ranking pass failed, using DB order: {e}")
    else:
        # ── Path B: no DB — search online for real prices first ──────────
        _step(state, "🌐 Searching online",
              f"No database loaded — searching for real ${budget:,} components...")
        components = search_pc_components(
            user_input=user_input,
            intent=intent,
            categories=CATEGORIES,
            n=3,
        )

        if components:
            found = sum(len(v) for v in components.values() if v)
            _step(state, "🌐 Online search complete", f"Found {found} real products with current prices")
        else:
            # ── Path C: online search failed — LLM knowledge fallback ────
            _step(state, "🤖 Using AI knowledge",
                  "Online search unavailable — generating from AI training data...")
            try:
                llm_result = _invoke_json(
                    system="You are an expert PC hardware advisor. Output ONLY valid JSON, no other text.",
                    human_content=build_candidates_prompt(user_input, intent, n=3),
                    required_keys=["components"],
                    max_tokens=4000,
                )
                components = llm_result.get("components", {})
                _step(state, "🤖 AI components ready", "Generated from model knowledge")
            except Exception as e:
                logger.error(f"LLM component generation failed: {e}")
                components = {}

    # Guarantee all 9 categories always present
    for cat in CATEGORIES:
        if not components.get(cat):
            components[cat] = [{"id": f"{cat.lower()}_fallback", "brand": "TBD",
                                 "name": f"Select {cat}", "price": 0,
                                 "specs": "—", "score": 5.0, "recommended": True}]

    # Pre-select recommended picks
    selections = {}
    for cat, prods in components.items():
        for p in prods:
            if p.get("recommended") and cat not in selections:
                selections[cat] = p
        if cat not in selections and prods:
            selections[cat] = prods[0]

    total_opts = sum(len(v) for v in components.values())
    _step(state, "⚙️ Components ready",
          f"{total_opts} options across {len(CATEGORIES)} categories "
          f"({'DB' if db_loaded else 'LLM'})")

    save_preference(user_input, use_cases, budget)
    return {"components": components, "selections": selections, "steps": []}