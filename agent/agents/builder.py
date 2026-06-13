"""
agent/agents/builder.py
────────────────────────────────────────────────────────────
PCBuildAgent
  Generates one complete, compatible PC build from a PlanResult.

  Price accuracy strategy (replaces static anchor tables):
  ─────────────────────────────────────────────────────────
  Instead of injecting a potentially-stale price list, we use
  three structural constraints that work regardless of currency
  or market timing:

  1. Budget-ratio constraint
     Each category's price ceiling is derived from the user's
     budget × the allocation percentage from PlanResult.
     The model cannot overspend on any single component
     without violating a concrete arithmetic rule.

  2. Price plausibility self-check (scratchpad)
     The model is instructed to write a brief reasoning step
     before producing the JSON.  Forcing explicit reasoning
     catches cases where the model would otherwise silently
     emit a hallucinated round number (¥15,000, $2,000 etc.).

  3. Anti-round-number rule
     Real retail prices end in 9, 5, 0 but rarely in clean
     thousands.  The model is told to output prices that look
     like actual retail SKUs, not ballpark estimates.
"""

from __future__ import annotations

import json

from ..chains import (
    ChatPromptTemplate,
    StrOutputParser,
    extract_json,
    fallback_build,
    make_llm,
    run_with_fallback,
)
from ..models import CATEGORIES, BuildResult, PlanResult
from ..usage import invoke_chain


# ─────────────────────────────────────────────────────────────
# Budget-ratio ceilings injected per build
# ─────────────────────────────────────────────────────────────

def _budget_ceilings(plan: PlanResult, currency_symbol: str) -> str:
    """
    Derive per-category price ceilings from the plan's budget_allocation.
    These are hard arithmetic facts the model can verify itself.
    """
    lines = [
        f"根据预算 {currency_symbol}{plan.budget:,.0f} 和分配比例，各类别价格上限为：",
    ]
    for cat, pct in plan.budget_allocation.items():
        ceiling = plan.budget * pct * 1.15   # 15% flex
        lines.append(f"  {cat}: 上限 {currency_symbol}{ceiling:,.0f}（预算的 {pct*100:.0f}%，含 15% 弹性）")
    lines.append("超出上限的配件必须替换为更低价位的型号，除非用户明确要求。")
    return "\n".join(lines)


class PCBuildAgent:
    """Generate one complete, compatible PC build from a plan."""

    def run(
        self,
        user_input: str,
        plan: PlanResult,
        currency_code: str = "CNY",
        currency_symbol: str = "¥",
        memory_context: str = "",
        product_context: str = "",
        policy_context: str = "",
    ) -> BuildResult:
        def generate() -> BuildResult:
            llm = make_llm(temperature=0.15)

            ceilings = _budget_ceilings(plan, currency_symbol)

            prompt = ChatPromptTemplate.from_messages([
                (
                    "system",
                    # ── Currency lock (system-level, harder to ignore) ──
                    f"You are an expert PC builder. The user communicates in Chinese.\n"
                    f"STRICT CURRENCY RULE: every single price in your output MUST be in "
                    f"{currency_code} ({currency_symbol}). "
                    f"The budget is {currency_symbol}{plan.budget:,.0f} {currency_code}. "
                    "If you find yourself writing a price that looks like USD, STOP and convert. "
                    "All descriptive text fields must be in Chinese. "
                    "Return only valid JSON.",
                ),
                (
                    "human",
                    f"""
用户需求：{{user_input}}

配置方案（预算单位：{currency_code}）：
{{plan_json}}

{ceilings}

{{memory_context}}

本地产品数据库候选：
{{product_context}}

确定性预算与价值策略：
{{policy_context}}

━━━ 生成步骤（请按顺序执行）━━━

步骤 1 — 价格自检（在输出 JSON 之前在内部完成，不要输出这一步）：
  对每个配件，心算：该配件的报价是否在上述价格上限之内？
  如果某个配件超出上限，立刻换成同类别性价比更高的型号。
  如果总价超出预算，优先降级非关键配件（机箱、风扇、散热）。

步骤 2 — 价格真实性检查（内部，不输出）：
  每个价格是否像真实零售价？（真实价格通常不是整千整百的魔法数字，
  例如 ¥899、¥1,299、¥3,490 而非 ¥1,000、¥15,000）。
  如果某个价格看起来是估算而非真实零售价，调整为最接近的合理值。

步骤 3 — 兼容性检查（内部，不输出）：
  CPU 插槽 ↔ 主板插槽是否一致？
  内存 DDR 世代 ↔ 主板支持是否一致？
  电源瓦数 ≥ CPU TDP + GPU TDP + 25% 余量？
  机箱是否支持主板尺寸、显卡长度、散热高度？

步骤 4 — 输出最终 JSON（只输出 JSON，不加任何说明）：
{{{{
  "build_name": "string",
  "budget": {plan.budget},
  "total_price": 0,
  "target_use_case": "string（中文）",
  "performance_summary": "string（中文）",
  "components": [
    {{{{
      "category": "CPU",
      "brand": "string",
      "name": "string",
      "quantity": 1,
      "price": 0,
      "specs": "string",
      "reason": "string（中文）",
      "compatibility_notes": "string（中文）",
      "product_id": "本地候选 ID；外部产品留空",
      "source_status": "local_verified | external_unverified",
      "evidence_url": "外部产品的核验链接；本地产品可留空"
    }}}}
  ],
  "compatibility_summary": "string（中文）",
  "upgrade_path": ["string（中文）"]
}}}}

必须包含的类别：{{categories}}

硬性规则：
- 所有价格单位：{currency_code}（{currency_symbol}）
- price 必须是单件价格，quantity 是实际购买数量，总行价 = price × quantity
- 风扇、硬盘等多个同型号零件必须填写真实 quantity，例如 6 个风扇应填写 quantity=6
- 如果产品名称本身是套装，quantity 表示购买的套装数量；不要同时把套装内数量再次乘算
- 总价不得超过预算 {currency_symbol}{plan.budget:,.0f}（允许 5% 以内误差）
- 每类别价格不得超过上表中的价格上限
- 价格必须像真实零售 SKU，不得使用整千整百的估算值
- CPU 插槽必须与主板匹配
- 内存 DDR 世代必须与主板匹配
- 电源余量 ≥ 25%
- 机箱必须容纳所有配件
- 如果数据库中的 GPU 只是芯片级参考型号（例如仅写 RTX 5080，而非具体板卡 SKU），
  不得编造显卡长度、厚度或供电接口；必须在 compatibility_notes 中写明无法严格核验。
- 如果用户要求全塔机箱，而本地候选没有全塔产品，不得用中塔机箱冒充满足要求；
  必须在 reason 和 compatibility_summary 中明确标记数据库缺失及约束未满足。
- 当 plan 的 target_resolution 或 fps_target 为 none 时，不得自行声称具体目标分辨率或帧率。
- 可以提出优于本地候选的外部产品，但必须使用精确品牌和型号，标记
  source_status=external_unverified，并提供 evidence_url；不得声称其已经通过验证。
""",
                ),
            ])

            chain = prompt | llm | StrOutputParser()
            raw = invoke_chain(chain, {
                "user_input":     user_input,
                "plan_json":      plan.model_dump_json(indent=2),
                "categories":     ", ".join(CATEGORIES),
                "memory_context": memory_context,
                "product_context": product_context,
                "policy_context": policy_context,
            }, "builder")
            return BuildResult(**extract_json(raw))

        return run_with_fallback(
            generate,
            lambda _: fallback_build(plan, currency_code=currency_code),
            "PCBuildAgent",
        )

    def repair(
        self,
        user_input: str,
        plan: PlanResult,
        build: BuildResult,
        validation: dict,
        currency_code: str = "CNY",
        currency_symbol: str = "¥",
        product_context: str = "",
        policy_context: str = "",
    ) -> BuildResult:
        """Repair only invalid components while preserving validated choices."""
        invalid_categories = {
            check["category"]
            for check in validation.get("product_checks", [])
            if check.get("status") == "external_unverified"
            or not check.get("price_pass", True)
        }
        compatibility_categories = {
            "cpu_socket": {"CPU", "Motherboard"},
            "ram_ddr": {"RAM", "Motherboard"},
            "psu_headroom": {"PSU"},
            "form_factor": {"Case", "Motherboard"},
            "budget": {"Case", "Cooling", "Fans", "Storage"},
        }
        compatibility_checks = validation.get("compatibility", {}).get("checks", {})
        for check_name, check_result in compatibility_checks.items():
            if not check_result.get("pass", True):
                invalid_categories.update(
                    compatibility_categories.get(check_name, set())
                )

        locked = [
            component.category
            for component in build.components
            if component.category not in invalid_categories
        ]

        def generate_repair() -> BuildResult:
            llm = make_llm(temperature=0)
            prompt = ChatPromptTemplate.from_messages([
                (
                    "system",
                    f"You repair PC builds under hard constraints. All prices must be "
                    f"in {currency_code} ({currency_symbol}). Return only valid JSON.",
                ),
                (
                    "human",
                    """
用户需求：
{user_input}

规划：
{plan_json}

当前配置：
{build_json}

验证失败：
{validation_json}

本地候选与价格范围：
{product_context}

策略：
{policy_context}

修复规则：
- 只替换失败类别：{invalid_categories}
- 锁定并保持其他类别不变：{locked_categories}
- 优先使用 local_verified 候选，并保持候选型号、product_id 和价格不变
- 外部产品必须提供精确型号和 evidence_url，且标记 external_unverified
- 修复后重新计算完整总价，并重新满足所有兼容性、预算和用户约束
- RAM quantity 表示物理内存条数量，price 表示单条价格
- 输出完整 BuildResult JSON，不要输出解释
""",
                ),
            ])
            chain = prompt | llm | StrOutputParser()
            raw = invoke_chain(chain, {
                "user_input": user_input,
                "plan_json": plan.model_dump_json(indent=2),
                "build_json": build.model_dump_json(indent=2),
                "validation_json": json.dumps(
                    {
                        "issues": validation.get("issues", []),
                        "warnings": validation.get("warnings", []),
                    },
                    ensure_ascii=False,
                ),
                "product_context": product_context,
                "policy_context": policy_context,
                "invalid_categories": ", ".join(sorted(invalid_categories)) or "unknown",
                "locked_categories": ", ".join(locked) or "none",
            }, "builder_repair")
            return BuildResult(**extract_json(raw))

        return run_with_fallback(
            generate_repair,
            lambda _: build,
            "PCBuildAgent.repair",
        )
