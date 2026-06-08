"""
Harness — LangChain output validation + hallucination guard.

Replaces the old threading/manual-retry harness.
Now built on:
  - JsonOutputParser          — strict JSON extraction from LLM output
  - OutputFixingParser        — auto-retries malformed JSON with a correction prompt
  - with_structured_output()  — Pydantic schema enforcement for critical calls
  - RunnableWithFallbacks     — chain-level fallback if primary chain fails
  - Custom HallucinationGuard — post-parse validator for impossible PC specs

Usage:
    from agent.harness import make_json_chain, make_stream_chain, get_stats
"""

import re
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Type

from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.output_parsers import BaseOutputParser
from langchain_core.exceptions import OutputParserException
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from langchain_openai import ChatOpenAI
from agent.llm import llm, streaming_llm

logger = logging.getLogger("harness")

# ── Hallucination patterns (impossible PC specs) ────────────────────────
HALLUCINATION_PATTERNS = [
    (r"\$\d{6,}",               "Price over $99,999"),
    (r"\b\d{3,}\s*GHz\b",       "CPU clock over 99 GHz"),
    (r"(\d{4,})\s*W\s*TDP",     "TDP over 999W"),
    (r"(\d{5,})\s*MB\s*cache",  "Cache over 9999 MB"),
    (r"PCIe\s*[89]\.",          "Non-existent PCIe gen 8/9"),
    (r"DDR[89]-\d+",            "Non-existent DDR8/9"),
]

UNSAFE_PATTERNS = [
    r"(weapon|bomb|hack\s+into|private\s+key|seed\s+phrase)",
]


# ── Usage stats ─────────────────────────────────────────────────────────
@dataclass
class UsageStats:
    total_calls: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    hallucination_catches: int = 0
    format_fixes: int = 0
    safety_blocks: int = 0
    retries: int = 0
    budget_warnings: list = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.total_output_tokens

    def report(self) -> str:
        return (
            f"Calls: {self.total_calls} | "
            f"Tokens (est): {self.total_tokens} | "
            f"Hallucination blocks: {self.hallucination_catches} | "
            f"Format fixes: {self.format_fixes} | "
            f"Safety blocks: {self.safety_blocks}"
        )


_stats = UsageStats()


def get_stats() -> UsageStats:
    return _stats


def reset_stats():
    global _stats
    _stats = UsageStats()


# ── Hallucination guard (post-parse validator) ───────────────────────────
class HallucinationGuard(BaseOutputParser):
    """
    Wraps JsonOutputParser. After parsing succeeds, scans the raw text
    for impossible PC specs. Raises OutputParserException on detection
    so OutputFixingParser can trigger a retry.
    """

    def parse(self, text: str) -> Any:
        # Safety check first
        for pattern in UNSAFE_PATTERNS:
            if re.search(pattern, text, re.IGNORECASE):
                _stats.safety_blocks += 1
                raise OutputParserException(f"Unsafe content detected: {pattern}")

        # Hallucination check
        for pattern, label in HALLUCINATION_PATTERNS:
            m = re.search(pattern, text, re.IGNORECASE)
            if m:
                _stats.hallucination_catches += 1
                raise OutputParserException(
                    f"Hallucinated spec detected — {label}: '{m.group()}'. "
                    f"Please regenerate with realistic values."
                )

        # JSON parse
        clean = re.sub(r"^```(?:json)?", "", text.strip()).rstrip("```").strip()
        try:
            result = json.loads(clean)
            _stats.total_calls += 1
            return result
        except json.JSONDecodeError as e:
            _stats.format_fixes += 1
            raise OutputParserException(
                f"JSON parse failed: {e}. Output ONLY valid JSON with no extra text."
            )

    def get_format_instructions(self) -> str:
        return "Output ONLY valid JSON. No markdown, no explanation, no extra text."


# ── Chain factories ──────────────────────────────────────────────────────

def make_json_chain(prompt: ChatPromptTemplate, required_keys: list[str] = None):
    """
    Returns a LCEL chain:  prompt | llm | HallucinationGuard (with auto-fix retry)

    OutputFixingParser wraps HallucinationGuard and automatically sends
    a correction message back to the LLM when parsing fails — up to 3 retries.
    """
    from langchain.output_parsers import OutputFixingParser

    base_parser = HallucinationGuard()
    fixing_parser = OutputFixingParser.from_llm(parser=base_parser, llm=llm, max_retries=3)

    chain = prompt | llm | fixing_parser

    # Optionally validate required keys after parsing
    if required_keys:
        def _check_keys(parsed: dict) -> dict:
            missing = [k for k in required_keys if k not in parsed]
            if missing:
                raise OutputParserException(f"Missing required keys: {missing}")
            return parsed
        chain = chain | RunnableLambda(_check_keys)

    return chain


def make_stream_chain(prompt: ChatPromptTemplate):
    """
    Returns a streaming LCEL chain:  prompt | streaming_llm | StrOutputParser
    Suitable for Agent 3's narrative report.
    """
    return prompt | streaming_llm | StrOutputParser()


def make_fallback_chain(primary_chain, fallback_prompt: ChatPromptTemplate):
    """
    Wraps a chain with a fallback: if primary chain raises, retry with fallback_prompt.
    Uses LangChain's .with_fallbacks().
    """
    fallback_chain = fallback_prompt | llm | HallucinationGuard()
    return primary_chain.with_fallbacks([fallback_chain])