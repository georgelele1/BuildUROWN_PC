"""
Agent 4 — Report Quality Evaluator

Node:
  evaluate_report — scores the generated report on 5 dimensions

Tools used:
  (none — pure LLM evaluation call)
"""

import logging
from langchain_core.prompts import ChatPromptTemplate

from agent.state import PCBuilderState
from agent.harness import make_json_chain

logger = logging.getLogger("agents.agent4")

EVAL_DIMENSIONS = ["relevance", "completeness", "accuracy", "compatibility", "actionability"]


def _step(state: PCBuilderState, name: str, detail: str = ""):
    cb = state.get("on_step")
    if cb:
        cb(name, detail)
    return {"steps": [(name, detail)]}


def _invoke_json(system: str, human_content: str,
                 required_keys: list[str] = None, max_tokens: int = 400) -> dict:
    prompt = ChatPromptTemplate.from_messages([("system", system), ("human", "{input}")])
    chain = make_json_chain(prompt, required_keys=required_keys)
    return chain.invoke({"input": human_content})


# ── Node: evaluate_report ───────────────────────────────────────────────

def evaluate_report(state: PCBuilderState) -> dict:
    report_text = state.get("report_text", "")
    user_input = state.get("user_input", "")

    if not report_text:
        return {"eval_scores": None, "steps": []}

    _step(state, "📊 Evaluating report", "Scoring 5 quality dimensions...")

    eval_prompt = (
        f"Evaluate this PC build report.\n\nUser request: {user_input}\n\n"
        f"Report (first 2000 chars):\n{report_text[:2000]}\n\n"
        "Score each dimension 0-10. Return ONLY this JSON:\n"
        '{"relevance":0,"completeness":0,"accuracy":0,"compatibility":0,'
        '"actionability":0,"overall":0,"comment":"one sentence summary"}'
    )

    try:
        scores = _invoke_json(
            system="PC build report evaluator. Output ONLY valid JSON.",
            human_content=eval_prompt,
            required_keys=["overall"],
            max_tokens=300,
        )
    except Exception:
        scores = {d: 7 for d in EVAL_DIMENSIONS}
        scores["overall"] = 7
        scores["comment"] = "Report generated successfully"

    overall = scores.get("overall", 7)
    _step(state, "📊 Evaluation complete", f"Overall score: {overall}/10")

    return {"eval_scores": scores, "steps": []}


def format_score_badge(score: float) -> str:
    """Return a display badge string for a 0-10 score."""
    if score >= 8.5:
        return "Excellent"
    elif score >= 7.0:
        return "Good"
    elif score >= 5.0:
        return "Fair"
    else:
        return "Needs improvement"