"""
agent/agents/evaluator.py
评估智能体：对配置方案进行两层验证。

第一层（Python 确定性检查，无 LLM 开销）：
  - 所有 9 个硬件类别均已包含
  - 总价不超过预算的 108%
  - 各配件价格不超过预算分配的 115%
  - 未经数据库验证的整数价格（疑似估算值）会触发警告

第二层（LLM 结构化审核）：
  模型需逐项回答清单，包括：
  插槽兼容性、DDR 代数匹配、电源余量、机箱容纳、用途匹配、价格合理性
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List

from ..chains import (
    ChatPromptTemplate,
    StrOutputParser,
    extract_json,
    make_llm,
    run_with_fallback,
)
from ..budget_policy import BuildPolicy
from ..models import CATEGORIES, BuildResult, EvalResult, PlanResult
from ..usage import invoke_chain


def _疑似估算价格(price: float) -> bool:
    """
    判断价格是否像 LLM 估算的魔法数字。
    真实零售价在 200 元以上时，很少恰好是 500 或 1000 的整数倍。
    """
    if price < 200:
        return False
    return price % 1000 == 0 or price % 500 == 0


def _标准化名称(value: str) -> str:
    """去除空格和特殊字符，转小写，用于名称比较。"""
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", value.lower())


def _配件键(category: str, brand: str, name: str) -> str:
    """生成配件的唯一标识键，用于与数据库候选匹配。"""
    return f"{category}:{_标准化名称(brand + name)}"


def _取候选字段(candidate: Any, field: str, default: Any = "") -> Any:
    """兼容 dict 和对象两种候选格式，安全取字段值。"""
    if isinstance(candidate, dict):
        return candidate.get(field, default)
    return getattr(candidate, field, default)


def _数据库价格验证(
    build: BuildResult,
    candidates: Dict[str, List[Any]],
) -> dict[str, dict[str, Any]]:
    """
    将配置中的配件与本地数据库候选进行名称匹配，
    返回已验证价格在数据库区间内的配件字典。
    """
    已验证: dict[str, dict[str, Any]] = {}

    for comp in build.components:
        comp_名称 = _标准化名称(comp.brand + comp.name)

        for candidate in candidates.get(comp.category, []):
            候选名称 = _标准化名称(
                str(_取候选字段(candidate, "brand"))
                + str(_取候选字段(candidate, "model"))
            )
            if comp_名称 != 候选名称:
                continue

            price_min = float(_取候选字段(candidate, "price_min", 0))
            price_max = float(_取候选字段(candidate, "price_max", 0))

            if price_min <= comp.price <= price_max:
                已验证[_配件键(comp.category, comp.brand, comp.name)] = {
                    "price": comp.price,
                    "range": [price_min, price_max],
                    "source": "local_product_database",
                }
            break

    return 已验证


def _确定性检查(
    plan: PlanResult,
    build: BuildResult,
    currency_symbol: str,
    candidates: Dict[str, List[Any]],
    build_policy: BuildPolicy | None,
) -> list[str]:
    """
    执行所有不需要 LLM 的确定性检查，返回发现的问题列表。
    """
    issues: list[str] = []
    已验证价格 = _数据库价格验证(build, candidates)

    # 检查 1：类别完整性
    现有类别 = {c.category for c in build.components}
    缺失类别 = [c for c in CATEGORIES if c not in 现有类别]
    if 缺失类别:
        issues.append(f"缺少类别：{', '.join(缺失类别)}")

    # 检查 2：总价超预算
    if build.total_price > plan.budget * 1.08:
        issues.append(
            f"总价超出预算 8% 以上："
            f"{currency_symbol}{build.total_price:,.0f} vs "
            f"{currency_symbol}{plan.budget:,.0f}"
        )

    # 检查 3：各配件价格超类别上限
    for comp in build.components:
        alloc = plan.budget_allocation.get(comp.category, 0)
        ceiling = plan.budget * alloc * 1.15
        if ceiling > 0 and comp.line_total > ceiling:
            issues.append(
                f"{comp.category}（{comp.brand} {comp.name} × {comp.quantity}）"
                f"总价 {currency_symbol}{comp.line_total:,.0f} "
                f"超出类别上限 {currency_symbol}{ceiling:,.0f}"
                f"（预算的 {alloc*100:.0f}% × 1.15）"
            )

    # 检查 4：策略最大占比（需要 build_policy）
    if build_policy:
        for comp in build.components:
            max_share = build_policy.maximum_shares.get(comp.category)
            if max_share is None:
                continue
            cap = plan.budget * max_share
            if comp.line_total > cap:
                issues.append(
                    f"[value_balance] {comp.category} 花费 "
                    f"{currency_symbol}{comp.line_total:,.0f} "
                    f"超过 {build_policy.profile}/{build_policy.budget_tier} 策略的"
                    f"最大占比 {max_share:.0%}（{currency_symbol}{cap:,.0f}）。"
                )

        # 检查 5：配件是否在数据库候选中
        for comp in build.components:
            if comp.category == "GPU" and comp.price == 0:
                continue
            key = _配件键(comp.category, comp.brand, comp.name)
            if key not in 已验证价格:
                issues.append(
                    f"[catalog_match] {comp.category} {comp.brand} {comp.name} "
                    "不在本次数据库候选中，无法确认价格与品质符合当前策略。"
                )

    # 检查 6：疑似估算价格（仅针对未被数据库验证的配件）
    for comp in build.components:
        key = _配件键(comp.category, comp.brand, comp.name)
        if _疑似估算价格(comp.price) and key not in 已验证价格:
            issues.append(
                f"{comp.category}（{comp.brand} {comp.name}）"
                f"价格 {currency_symbol}{comp.price:,.0f} 疑似估算值，请核实是否为真实零售价。"
            )

    return issues


class EvaluatorAgent:
    """对配置方案进行两层审核：确定性检查 + LLM 结构化清单审核。"""

    def run(
        self,
        plan: PlanResult,
        build: BuildResult,
        currency_code: str = "CNY",
        currency_symbol: str = "¥",
        memory_context: str = "",
        reference_candidates: Dict[str, List[Any]] | None = None,
        build_policy: BuildPolicy | None = None,
        exchange_rate: float = 7.25,
    ) -> EvalResult:

        # 第一层：确定性检查
        issues = _确定性检查(
            plan, build, currency_symbol,
            reference_candidates or {},
            build_policy,
        )
        已验证价格 = _数据库价格验证(build, reference_candidates or {})

        def LLM审核() -> EvalResult:
            llm = make_llm(temperature=0)
            prompt = ChatPromptTemplate.from_messages([
                (
                    "system",
                    f"You are a strict PC build auditor. "
                    f"All prices are in {currency_code} ({currency_symbol}). "
                    "You must answer every checklist item explicitly. "
                    "All output text must be in Chinese. "
                    "Return only valid JSON.",
                ),
                (
                    "human",
                    """
审核以下电脑配置。所有价格单位：{currency_code}（{currency_symbol}）。

配置方案：
{plan_json}

最终配置：
{build_json}

已发现的确定性问题（必须包含在你的输出中）：
{issues}

{memory_context}

数据库价格验证结果：
{verified_prices}

━━━ 请逐项回答以下检查清单 ━━━

□ CPU插槽兼容性：CPU插槽型号是否与主板一致？
□ 内存兼容性：内存DDR世代是否与主板支持的一致？
□ 电源余量：(CPU TDP + GPU TDP) × 1.25 ≤ 电源标称瓦数？（请写出计算过程）
□ 机箱容纳性：主板尺寸/显卡长度/散热高度是否在机箱规格内？
□ 用途匹配度：GPU性能档次是否满足目标分辨率/帧率？
□ 价格合理性：优先使用数据库验证结果。已落入数据库价格区间的价格即使为整数，
  也不得仅因数字形态判为估算值；只审核未验证价格或超出区间的价格。
□ 预算符合度：总价是否在预算 {currency_symbol}{budget_limit} 的 108% 以内？

返回 ONLY JSON：
{{
  "passed": true,
  "score": 8,
  "checklist": {{
    "cpu_socket":    {{"pass": true,  "note": "Ryzen 5 5600X AM4 ↔ B550 AM4 ✓"}},
    "ram_ddr":       {{"pass": true,  "note": "DDR4 ↔ B550 DDR4 ✓"}},
    "psu_headroom":  {{"pass": true,  "note": "65W+115W=180W × 1.25=225W ≤ 550W ✓"}},
    "case_fit":      {{"pass": true,  "note": "mATX主板 + 310mm显卡 + 158mm散热 均在规格内 ✓"}},
    "use_case_fit":  {{"pass": true,  "note": "RTX 3060满足1080p高帧率 ✓"}},
    "price_realism": {{"pass": true,  "note": "所有价格符合零售区间"}},
    "budget_fit":    {{"pass": true,  "note": "总价¥4,850 在预算¥5,000的108%以内 ✓"}}
  }},
  "issues":      ["问题描述（中文）"],
  "fixes":       ["修复建议（中文）"],
  "final_notes": "一句话总结（中文）"
}}
""",
                ),
            ])

            chain = prompt | llm | StrOutputParser()
            raw = invoke_chain(chain, {
                "plan_json":       plan.model_dump_json(indent=2),
                "build_json":      build.model_dump_json(indent=2),
                "issues":          json.dumps(issues, ensure_ascii=False),
                "memory_context":  memory_context,
                "verified_prices": json.dumps(已验证价格, ensure_ascii=False, separators=(",", ":")),
                "currency_code":   currency_code,
                "currency_symbol": currency_symbol,
                "budget_limit":    f"{plan.budget:,.0f}",
            }, "evaluator")

            data = extract_json(raw)
            result = EvalResult(
                passed=data.get("passed", not bool(issues)),
                score=int(data.get("score", 7)),
                issues=data.get("issues", []),
                fixes=data.get("fixes", []),
                final_notes=data.get("final_notes", ""),
                checklist=data.get("checklist", {}),
            )

            # 将确定性检查的问题合并进结果
            for issue in issues:
                if issue not in result.issues:
                    result.issues.append(issue)
            if issues:
                result.passed = False
                result.score = min(result.score, 7)

            # 将 LLM 审核中失败的清单项提升为问题
            for key, item in data.get("checklist", {}).items():
                if not item.get("pass", True):
                    note = item.get("note", key)
                    if note not in result.issues:
                        result.issues.append(f"[{key}] {note}")
                    result.passed = False
                    result.score = min(result.score, 6)

            return result

        def 备用评估(_: Exception) -> EvalResult:
            return EvalResult(
                passed=not issues,
                score=7 if not issues else 5,
                issues=issues,
                fixes=["请手动检查零件兼容性。"] if issues else [],
                final_notes="备用评估器已启用。",
            )

        return run_with_fallback(LLM审核, 备用评估, "EvaluatorAgent")
