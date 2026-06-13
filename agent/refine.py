"""
agent/refine.py
修改智能体：对现有配置方案应用用户请求的修改，无需重跑完整流水线。

支持的修改类型（自动识别）：
  - 预算调整：如"预算改成8000元"
  - 配件更换：如"换一块更好的显卡"
  - 品牌偏好：如"不要Intel"
  - 用途变更：如"加上视频剪辑需求"
  - 自由修改：其他任何描述，原文传入 LLM
"""

from __future__ import annotations

import re
from typing import List

from pydantic import BaseModel, Field

from .chains import (
    ChatPromptTemplate,
    StrOutputParser,
    extract_json,
    make_llm,
    run_with_fallback,
)
from .models import BuildResult, EvalResult, PlanResult
from .agents.evaluator import EvaluatorAgent
from .agents.builder import _budget_ceilings
from .usage import invoke_chain


class RefineResult(BaseModel):
    """修改后的配置方案及变更日志。"""
    plan: PlanResult
    build: BuildResult
    evaluation: EvalResult
    change_log: List[str] = Field(default_factory=list)
    modification_summary: str = ""


def _解析新预算(original_budget: float, modification: str) -> float:
    """
    从修改请求中提取新预算。
    支持百分比调整（如"增加20%"）和绝对值设定（如"预算改成8000元"）。
    若未提及预算，返回原预算。
    """
    if not re.search(r"预算|預算|budget", modification, re.I):
        return original_budget

    # 百分比调整，如"增加20%"或"降低15%"
    百分比匹配 = re.search(
        r"(增加|提高|上调|提升|降低|减少|下调)\s*(\d+(?:\.\d+)?)\s*%",
        modification,
    )
    if 百分比匹配:
        方向, 数值 = 百分比匹配.groups()
        factor = float(数值) / 100
        if 方向 in ("降低", "减少", "下调"):
            factor = -factor
        return round(original_budget * (1 + factor), 2)

    # 绝对值设定，如"预算改成8000元"
    绝对值匹配 = re.search(
        r"(?:预算|預算|budget)\s*(?:改成|调整为|調整為|设为|設定為|到|为|是|[:：])?\s*"
        r"[¥$€£₩]?\s*(\d+(?:\.\d+)?)",
        modification,
        re.I,
    )
    if 绝对值匹配:
        return float(绝对值匹配.group(1))

    return original_budget


_refined_budget = _解析新预算


class RefineAgent:
    """
    接收现有配置和用户修改请求，返回修改后的配置。
    修改完成后自动调用 EvaluatorAgent 重新评分。
    """

    def run(
        self,
        original_plan: PlanResult,
        original_build: BuildResult,
        modification: str,
        currency_code: str = "CNY",
        currency_symbol: str = "¥",
    ) -> RefineResult:

        def 调用LLM修改配置() -> RefineResult:
            new_budget = _解析新预算(original_plan.budget, modification)
            working_plan = original_plan.model_copy(update={"budget": new_budget})
            llm = make_llm(temperature=0.15)
            ceilings = _budget_ceilings(working_plan, currency_symbol)

            prompt = ChatPromptTemplate.from_messages([
                (
                    "system",
                    f"You are an expert PC builder helping a user refine an existing build. "
                    f"ALL prices must be in {currency_code} ({currency_symbol}). "
                    "All descriptive text fields must be in Chinese. "
                    "Return only valid JSON.",
                ),
                (
                    "human",
                    f"""
用户有一套现有配置需要修改。

原始方案（预算单位：{currency_code}）：
{{original_plan_json}}

原始配置：
{{original_build_json}}

{ceilings}

用户修改请求：
{{modification}}

执行步骤：

步骤 1（内部，不输出）— 价格自检：
  新增或更换的配件是否在上述价格上限内？超出则替换为同类别更低价位型号。
  价格是否像真实零售 SKU（非整千整百估算值）？

步骤 2（内部，不输出）— 兼容性检查：
  修改后 CPU插槽/内存DDR/电源余量/机箱容纳 是否仍然兼容？

步骤 3 — 输出 JSON：

只返回以下两个顶层键的 JSON：

1. "build" — 完整的修改后配置（与原配置相同的 schema）

2. "change_log" — 描述每处变更的中文字符串数组：
   示例：["将显卡从 RTX 3060 升级为 RTX 4070，价格从 ¥1600 增至 ¥3600"]

3. "modification_summary" — 一句话概括本次修改（中文）

规则：
- 所有价格单位：{currency_code}（{currency_symbol}）
- price 是单件价格；quantity 是实际购买数量；总行价 = price × quantity
- RAM 按实际内存条计数：2x16GB/16GBx2 必须 quantity=2，price 为单条价格
- 仅修改用户要求的部分；若兼容性被迫关联改动则一并调整
- 预算增加时，优先升级最明显的性能瓶颈
- 预算减少时，优先降级最贵的非关键配件
- change_log 必须列出每一个变更的配件（名称、旧价 → 新价）
""",
                ),
            ])

            chain = prompt | llm | StrOutputParser()
            raw = invoke_chain(chain, {
                "original_plan_json":  working_plan.model_dump_json(indent=2),
                "original_build_json": original_build.model_dump_json(indent=2),
                "modification":        modification,
                "ceilings":            ceilings,
            }, "refine")

            data = extract_json(raw)
            revised_build = BuildResult(**data["build"])
            revised_build.budget = new_budget

            # 对修改后的配置重新评估
            revised_eval = EvaluatorAgent().run(
                working_plan, revised_build,
                currency_code=currency_code,
                currency_symbol=currency_symbol,
            )

            return RefineResult(
                plan=working_plan,
                build=revised_build,
                evaluation=revised_eval,
                change_log=data.get("change_log", []),
                modification_summary=data.get("modification_summary", ""),
            )

        def 修改失败备用(exc: Exception) -> RefineResult:
            """修改失败时保留原始配置并说明原因。"""
            original_eval = EvaluatorAgent().run(
                original_plan, original_build,
                currency_code=currency_code,
                currency_symbol=currency_symbol,
            )
            return RefineResult(
                plan=original_plan,
                build=original_build,
                evaluation=original_eval,
                change_log=[f"修改失败，已保留原始配置。错误：{exc}"],
                modification_summary="修改未能完成，请重试。",
            )

        return run_with_fallback(调用LLM修改配置, 修改失败备用, "RefineAgent")
