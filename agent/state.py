"""
Shared LangGraph state definition.
Imported by every agent file and by loop.py.
"""

import operator
from typing import Annotated, Callable, Optional, TypedDict


class PCBuilderState(TypedDict):
    # ── Input ──────────────────────────────────────────────────────
    user_input: str
    on_step: Optional[Callable]       # UI progress callback

    # ── Agent 1: Intent + Components ───────────────────────────────
    intent: dict                      # budget, use_cases, tier, is_ai_ml, …
    components: dict                  # { "CPU": [...], "GPU": [...], … }
    budget_warning: Optional[dict]    # set when budget < MIN_VIABLE_BUDGET

    # ── Agent 2: Images ────────────────────────────────────────────
    image_map: dict                   # { product_id: url_or_None }

    # ── Agent 3: Compatibility + Report ────────────────────────────
    selections: dict                  # user-chosen or auto-selected components
    compatibility: dict               # { compatible, checks, conflicts }
    alternatives: Optional[dict]      # cheaper swap suggestions
    report_text: str                  # streamed Markdown report
    build_meta: Optional[dict]        # badges, score, name, TDP, fps, …

    # ── Agent 4: Evaluator ─────────────────────────────────────────
    eval_scores: Optional[dict]       # { overall, relevance, … }

    # ── Accumulated step log for UI ────────────────────────────────
    steps: Annotated[list, operator.add]


def empty_state(user_input: str = "", on_step: Callable = None) -> PCBuilderState:
    """Return a fully initialised blank state."""
    return PCBuilderState(
        user_input=user_input,
        on_step=on_step,
        intent={},
        components={},
        budget_warning=None,
        image_map={},
        selections={},
        compatibility={},
        alternatives=None,
        report_text="",
        build_meta=None,
        eval_scores=None,
        steps=[],
    )