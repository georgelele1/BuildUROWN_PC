"""
agent/usage.py
LLM 调用的 Token 消耗和耗时统计模块。
通过 context variable 实现线程安全的会话级追踪，无需全局变量。
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from threading import Lock
from time import perf_counter
from typing import Any, Iterator
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler


@dataclass
class UsageEvent:
    """单次 LLM 调用的统计记录。"""
    label: str            # 调用来源（智能体名称）
    model: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    elapsed_seconds: float
    succeeded: bool = True


class UsageTracker:
    """线程安全的 Token 消耗追踪器，收集当前会话内所有 LLM 调用的统计信息。"""

    def __init__(self) -> None:
        self._events: list[UsageEvent] = []
        self._lock = Lock()

    def add(self, event: UsageEvent) -> None:
        with self._lock:
            self._events.append(event)

    def summary(self) -> dict[str, Any]:
        """返回当前会话的汇总统计，包含各智能体的分组数据。"""
        with self._lock:
            events = list(self._events)
        return {
            "input_tokens":    sum(e.input_tokens for e in events),
            "output_tokens":   sum(e.output_tokens for e in events),
            "total_tokens":    sum(e.total_tokens for e in events),
            "llm_calls":       len(events),
            "elapsed_seconds": round(sum(e.elapsed_seconds for e in events), 3),
            "by_agent":        _按智能体分组(events),
            "events":          [asdict(e) for e in events],
        }


def _按智能体分组(events: list[UsageEvent]) -> dict[str, dict[str, Any]]:
    """将调用事件按智能体名称分组汇总。"""
    grouped: dict[str, dict[str, Any]] = {}
    for event in events:
        current = grouped.setdefault(event.label, {
            "input_tokens": 0, "output_tokens": 0,
            "total_tokens": 0, "calls": 0, "elapsed_seconds": 0.0,
        })
        current["input_tokens"]    += event.input_tokens
        current["output_tokens"]   += event.output_tokens
        current["total_tokens"]    += event.total_tokens
        current["calls"]           += 1
        current["elapsed_seconds"]  = round(current["elapsed_seconds"] + event.elapsed_seconds, 3)
    return grouped


# 当前会话的追踪器（通过 context variable 实现线程隔离）
_当前追踪器: ContextVar[UsageTracker | None] = ContextVar(
    "pc_builder_usage_tracker",
    default=None,
)


@contextmanager
def usage_session() -> Iterator[UsageTracker]:
    """
    开启一个 Token 追踪会话。
    在 with 块内的所有 LLM 调用都会被自动记录。
    """
    tracker = UsageTracker()
    token = _当前追踪器.set(tracker)
    try:
        yield tracker
    finally:
        _当前追踪器.reset(token)


class _UsageCallback(BaseCallbackHandler):
    """LangChain 回调处理器：在每次 LLM 调用完成时记录 Token 消耗和耗时。"""

    def __init__(self, tracker: UsageTracker, label: str) -> None:
        self.tracker = tracker
        self.label = label
        self._开始时间: dict[UUID, float] = {}

    def on_llm_start(self, serialized: dict[str, Any], prompts: list[str], *, run_id: UUID, **kwargs: Any) -> None:
        self._开始时间[run_id] = perf_counter()

    def on_llm_end(self, response: Any, *, run_id: UUID, **kwargs: Any) -> None:
        input_tokens, output_tokens, total_tokens, model = _从响应中提取Token(response)
        self.tracker.add(UsageEvent(
            label=self.label,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            elapsed_seconds=round(perf_counter() - self._开始时间.pop(run_id, perf_counter()), 3),
        ))

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self.tracker.add(UsageEvent(
            label=self.label,
            model="",
            input_tokens=0, output_tokens=0, total_tokens=0,
            elapsed_seconds=round(perf_counter() - self._开始时间.pop(run_id, perf_counter()), 3),
            succeeded=False,
        ))


def _从响应中提取Token(response: Any) -> tuple[int, int, int, str]:
    """从 LangChain LLM 响应对象中提取 Token 统计数据和模型名称。"""
    usage: dict[str, Any] = {}
    model = ""

    # 从 llm_output 取基础信息
    llm_output = getattr(response, "llm_output", None) or {}
    usage.update(llm_output.get("token_usage") or llm_output.get("usage") or {})
    model = str(llm_output.get("model_name") or llm_output.get("model") or "")

    # 从第一个 generation 取更详细的 metadata
    generations = getattr(response, "generations", None) or []
    if generations and generations[0]:
        message = getattr(generations[0][0], "message", None)
        if message is not None:
            usage.update(getattr(message, "usage_metadata", None) or {})
            metadata = getattr(message, "response_metadata", None) or {}
            model = str(metadata.get("model_name") or metadata.get("model") or model)

    input_tokens  = int(usage.get("input_tokens",  usage.get("prompt_tokens",     0)) or 0)
    output_tokens = int(usage.get("output_tokens", usage.get("completion_tokens", 0)) or 0)
    total_tokens  = int(usage.get("total_tokens",  input_tokens + output_tokens)      or 0)
    return input_tokens, output_tokens, total_tokens, model


def invoke_chain(chain: Any, inputs: dict[str, Any], label: str) -> Any:
    """
    调用 LangChain chain，若当前在 usage_session 中则自动追踪 Token 消耗。
    """
    tracker = _当前追踪器.get()
    if tracker is None:
        return chain.invoke(inputs)
    return chain.invoke(inputs, config={"callbacks": [_UsageCallback(tracker, label)]})


def current_usage_summary() -> dict[str, Any]:
    """返回当前会话的 Token 消耗汇总；会话外调用时返回空统计。"""
    tracker = _当前追踪器.get()
    return tracker.summary() if tracker is not None else UsageTracker().summary()


def record_external_usage(label: str, usage: Any, elapsed_seconds: float, model: str) -> None:
    """
    手动记录非 LangChain 调用的 Token 消耗（如 OpenAI Images API）。
    若当前不在 usage_session 中，则忽略。
    """
    tracker = _当前追踪器.get()
    if tracker is None or usage is None:
        return
    data = usage.model_dump() if hasattr(usage, "model_dump") else dict(usage)
    input_tokens  = int(data.get("input_tokens",  data.get("prompt_tokens",     0)) or 0)
    output_tokens = int(data.get("output_tokens", data.get("completion_tokens", 0)) or 0)
    tracker.add(UsageEvent(
        label=label,
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=int(data.get("total_tokens", input_tokens + output_tokens) or 0),
        elapsed_seconds=round(elapsed_seconds, 3),
    ))
