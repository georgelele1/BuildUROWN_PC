"""
Agent 5 — Accessory & Peripheral Recommender

Entry point: run_accessory_agent()

Tools used:
  tools.writer.save_report  (existing)
"""

import logging
from typing import Callable, Generator
from langchain_core.prompts import ChatPromptTemplate

from agent.harness import make_stream_chain
from agent.prompt import SYSTEM_PROMPT, build_accessory_prompt
from tools.writer import save_report

logger = logging.getLogger("agents.agent5")


def run_accessory_agent(
    selected_build: dict,
    acc_budget: float,
    extra_needs: list[str],
    on_step: Callable = None,
) -> Generator[str, None, None]:
    """
    Stream peripheral and accessory recommendations for a completed build.

    Args:
        selected_build: The full selections dict from the completed build
        acc_budget:     Budget in USD for accessories
        extra_needs:    List of specific items the user mentioned
        on_step:        UI progress callback

    Yields:
        Text chunks for streaming display.
    """
    if on_step:
        on_step("🎮 Peripheral recommendations", f"Budget: ${acc_budget:,}")

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{input}"),
    ])
    chain = make_stream_chain(prompt)

    full = ""
    for chunk in chain.stream({
        "input": build_accessory_prompt(selected_build, acc_budget, extra_needs)
    }):
        full += chunk
        if on_step:
            on_step("__STREAM__", chunk)
        yield chunk

    if full:
        gpu = selected_build.get("GPU", {})
        label = f"accessories_{gpu.get('brand','')}_{gpu.get('name','')}".replace(" ", "_")
        save_report(full, label)
        if on_step:
            on_step("✅ Done", "Peripheral recommendations saved")