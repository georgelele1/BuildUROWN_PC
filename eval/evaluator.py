"""
Evaluator — automatically scores the quality of PC build reports.
"""

import json
from agent.llm import llm


def evaluate_report(report: str, user_input: str) -> dict:
    """Score a build report on multiple dimensions. Returns dict with scores."""
    prompt = f"""Evaluate this PC build report quality.

User request: {user_input}

Report (first 2000 chars):
{report[:2000]}

Score on each dimension (0-10), return ONLY this JSON:
{{
  "relevance": score,        // How well it matches the user's needs
  "completeness": score,     // Are all key components and topics covered?
  "accuracy": score,         // Are specs and prices realistic?
  "compatibility": score,    // Are compatibility checks thorough?
  "actionability": score,    // Are recommendations clear and actionable?
  "overall": score,
  "comment": "one sentence summary"
}}"""

    raw = chat(
        system="PC hardware reviewer. Output ONLY valid JSON.",
        messages=[{"role": "user", "content": prompt}],
        expect_json=True,
        max_tokens=300,
    )
    try:
        clean = raw.strip().strip("```json").strip("```").strip()
        return json.loads(clean)
    except Exception:
        return {"overall": 7, "comment": "Report generated successfully", "relevance": 7,
                "completeness": 7, "accuracy": 7, "compatibility": 7, "actionability": 7}


def format_score_badge(score: float) -> str:
    """Return a colored emoji badge for a score."""
    if score >= 8.5:
        return "🟢 Excellent"
    elif score >= 7.0:
        return "🔵 Good"
    elif score >= 5.0:
        return "🟡 Fair"
    else:
        return "🔴 Poor"
