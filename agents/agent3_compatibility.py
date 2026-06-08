"""
Agent 3 — Compatibility Checker + Budget Optimizer + Report Generator

Nodes:
  check_compatibility   — deterministic rule engine (no LLM)
  fix_conflicts         — replaces bad parts from product DB (no LLM)
  check_budget_overage  — calculates total vs budget
  find_alternatives     — tool: budget_optimizer.find_cheaper_alternatives
  generate_report       — streaming Markdown report
  generate_meta         — benchmark tool + LLM for creative fields only

Tools used:
  rules.engine.check_compatibility            (deterministic)
  tools.budget_optimizer.find_cheaper_alternatives
  tools.budget_optimizer.calculate_build_total
  tools.benchmark_lookup.lookup_performance_score
  tools.benchmark_lookup.lookup_fps
  tools.benchmark_lookup.lookup_cpu_benchmark
  tools.benchmark_lookup.lookup_gpu_benchmark
  tools.rag_retriever.retrieve_similar_builds
  tools.rag_retriever.save_build_to_rag
  tools.writer.save_report
"""

import json
import logging
from langchain_core.prompts import ChatPromptTemplate

from agent.state import PCBuilderState
from agent.harness import make_json_chain, make_stream_chain
from agent.prompt import SYSTEM_PROMPT, build_report_prompt
from agent.memory import save_build, remember_session
from tools.compatibility_engine import check_compatibility as rule_check_compatibility
from database.products import get_candidates
from tools.budget_optimizer import find_cheaper_alternatives, calculate_build_total
from tools.benchmark_lookup import (
    lookup_performance_score, lookup_fps,
    lookup_cpu_benchmark, lookup_gpu_benchmark,
)
from tools.rag_retriever import retrieve_similar_builds, save_build_to_rag
from tools.writer import save_report

logger = logging.getLogger("agents.agent3")


def _step(state: PCBuilderState, name: str, detail: str = ""):
    cb = state.get("on_step")
    if cb:
        cb(name, detail)
    return {"steps": [(name, detail)]}


def _invoke_json(system: str, human_content: str,
                 required_keys: list[str] = None, max_tokens: int = 1000) -> dict:
    prompt = ChatPromptTemplate.from_messages([("system", system), ("human", "{input}")])
    chain = make_json_chain(prompt, required_keys=required_keys)
    return chain.invoke({"input": human_content})


# ── Node: check_compatibility ───────────────────────────────────────────

def check_compatibility(state: PCBuilderState) -> dict:
    selections = state["selections"]
    _step(state, "🔍 Checking compatibility",
          f"Running rule engine on {len(selections)} components...")

    report = rule_check_compatibility(selections)
    compatibility = report.to_dict()

    if report.compatible:
        _step(state, "✅ Compatibility passed",
              f"All {len(report.checks)} rules passed")
    else:
        failed = [r.rule for r in report.conflicts]
        _step(state, "⚠️ Conflicts detected",
              f"{len(report.conflicts)} rule(s) failed: {', '.join(failed)}")

    return {"compatibility": compatibility, "steps": []}


# ── Node: fix_conflicts ─────────────────────────────────────────────────

def fix_conflicts(state: PCBuilderState) -> dict:
    conflicts = state["compatibility"].get("conflicts", [])
    selections = dict(state["selections"])
    budget = state["intent"].get("budget", 1500)
    use_cases = state["intent"].get("use_cases", ["General"])

    _step(state, "🔧 Fixing conflicts",
          f"Replacing {len(conflicts)} incompatible component(s) from DB...")

    for conflict in conflicts:
        cat = conflict.get("category") or conflict.get("fix_category")
        if not cat or cat not in selections:
            continue

        current_price = selections[cat].get("price", 0)
        max_price = max(current_price + 100, int(budget * 0.15))
        current_id = selections[cat].get("id", "")

        # Tool: product DB lookup
        candidates = get_candidates(cat, budget_share=max_price, use_cases=use_cases, n=5)
        replacement = next(
            (r for r in candidates if r["id"] != current_id),
            candidates[0] if candidates else None,
        )
        if replacement:
            selections[cat] = replacement
            _step(state, f"🔧 Fixed {cat}",
                  f"-> {replacement.get('brand','')} {replacement.get('name','')} (DB)")
        else:
            _step(state, f"⚠️ No DB fix for {cat}",
                  conflict.get("fix_suggestion", "Manual selection needed"))

    updated_compat = rule_check_compatibility(selections).to_dict()
    _step(state, "✅ Conflicts resolved",
          "Build is now " + ("compatible" if updated_compat.get("compatible") else "best-effort fixed"))

    return {"selections": selections, "compatibility": updated_compat, "steps": []}


# ── Node: check_budget_overage ──────────────────────────────────────────

def check_budget_overage(state: PCBuilderState) -> dict:
    # Tool: calculate total
    result = calculate_build_total(selections=state["selections"])
    total = result["total"]
    budget = state["intent"].get("budget", 1500)

    if total > budget:
        over_by = total - budget
        _step(state, "⚠️ Over budget",
              f"${total:,} exceeds ${budget:,} by ${over_by:,}")
    else:
        _step(state, "✅ Within budget",
              f"${total:,} of ${budget:,} (${budget - total:,} remaining)")

    return {"steps": []}


# ── Node: find_alternatives ─────────────────────────────────────────────

def find_alternatives(state: PCBuilderState) -> dict:
    intent = state["intent"]
    selections = state["selections"]
    budget = intent.get("budget", 1500)
    use_cases = intent.get("use_cases", ["General"])

    # Tool: budget optimizer
    alternatives = find_cheaper_alternatives(selections=selections, budget=budget, use_cases=use_cases)

    savings = alternatives.get("total_possible_savings", 0)
    _step(state, "💡 Alternatives found",
          f"${savings:,} possible savings across {len(alternatives.get('swaps', []))} swaps")

    return {"alternatives": alternatives, "steps": []}


# ── Node: generate_report ───────────────────────────────────────────────

def generate_report(state: PCBuilderState) -> dict:
    user_input = state["user_input"]
    intent = state["intent"]
    selections = state["selections"]
    compatibility = state.get("compatibility", {})
    alternatives = state.get("alternatives")
    use_cases = intent.get("use_cases", ["General"])
    budget = intent.get("budget", 1500)
    total = sum(p.get("price", 0) for p in selections.values())

    _step(state, "✍️ Generating report", "Streaming build analysis...")

    # Tool: retrieve similar builds for context
    rag_ctx = retrieve_similar_builds(query=f"{user_input} {' '.join(use_cases)}", n=2)

    report_prompt_text = build_report_prompt(user_input, intent, selections, compatibility, alternatives)
    if rag_ctx:
        report_prompt_text += f"\n\nSimilar build context:\n{rag_ctx[:400]}"

    prompt = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", "{input}")])
    chain = make_stream_chain(prompt)

    full_report = ""
    for chunk in chain.stream({"input": report_prompt_text}):
        full_report += chunk
        cb = state.get("on_step")
        if cb:
            cb("__STREAM__", chunk)

    if full_report:
        # Tool: save to disk + RAG store
        save_report(full_report, user_input)
        save_build_to_rag(query=user_input, report=full_report)
        save_build(user_input, use_cases, budget, total, selections)
        remember_session("assistant", full_report[:300])
        _step(state, "✅ Report saved", f"${total:,} build · {len(selections)} components")

    return {"report_text": full_report, "steps": []}


# ── Node: generate_meta ─────────────────────────────────────────────────

def generate_meta(state: PCBuilderState) -> dict:
    intent = state["intent"]
    selections = state["selections"]
    compatibility = state.get("compatibility", {})
    use_cases = intent.get("use_cases", ["General"])
    budget = intent.get("budget", 1500)
    total = sum(p.get("price", 0) for p in selections.values())
    over_budget = total > budget

    cpu_bid = selections.get("CPU", {}).get("benchmark_id", "")
    gpu_bid = selections.get("GPU", {}).get("benchmark_id", "")

    # Tool: real benchmark data
    perf_score = lookup_performance_score(cpu_benchmark_id=cpu_bid, gpu_benchmark_id=gpu_bid, use_cases=use_cases)
    fps = lookup_fps(gpu_benchmark_id=gpu_bid, resolution=intent.get("resolution_target", "1440p") or "1440p")
    cpu_b = lookup_cpu_benchmark(benchmark_id=cpu_bid)
    gpu_b = lookup_gpu_benchmark(benchmark_id=gpu_bid)

    cpu_tdp = selections.get("CPU", {}).get("tdp") or 65
    gpu_tdp = selections.get("GPU", {}).get("tdp") or 150
    est_watts = int((cpu_tdp + gpu_tdp) * 1.3)

    # LLM: only creative / narrative fields
    parts_str = ', '.join(f"{cat}: {p.get('brand','')} {p.get('name','')}" for cat, p in selections.items())
    creative_prompt = (
        f"PC build: {parts_str}\n"
        f"Performance score: {perf_score}/100 | FPS: {fps} | Use cases: {', '.join(use_cases)}\n"
        f"Total: ${total:,} | Budget: ${budget:,} | Over budget: {over_budget}\n\n"
        "Return ONLY this JSON:\n"
        '{"build_name":"creative 2-4 word name","tier":"Entry|Mid-range|High-end|Enthusiast",'
        '"badges":[{"label":"max 12 chars","type":"blue|green|amber"}],'
        '"bottleneck":"one sentence","compatibility_notes":"one sentence"}'
    )
    try:
        creative = _invoke_json(
            system="PC build naming expert. Output ONLY valid JSON.",
            human_content=creative_prompt,
            required_keys=["build_name"],
            max_tokens=300,
        )
    except Exception:
        creative = {"build_name": "Custom Build", "tier": "Mid-range",
                    "badges": [], "bottleneck": "Verify manually",
                    "compatibility_notes": "Rule engine validated"}

    meta = {
        **creative,
        "performance_score": perf_score,
        "fps_estimates": fps,
        "cpu_tdp": cpu_tdp,
        "gpu_tdp": gpu_tdp,
        "estimated_watts": est_watts,
        "compatibility_ok": compatibility.get("compatible", True),
        "over_budget": over_budget,
        "budget_diff": total - budget,
    }

    _step(state, "🖥️ Build complete",
          f"{meta.get('build_name')} · {meta.get('tier')} · {perf_score}/100")

    return {"build_meta": meta, "steps": []}