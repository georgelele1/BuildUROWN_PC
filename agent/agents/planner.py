"""
agent/agents/planner.py
规划智能体：将用户的中文自然语言需求解析为结构化的 PlanResult。

预算金额始终以用户选择的货币存储，不做单位转换。
"""

from __future__ import annotations

from ..chains import (
    ChatPromptTemplate,
    StrOutputParser,
    extract_json,
    fallback_plan,
    make_llm,
    run_with_fallback,
)
from ..models import PlanResult
from ..usage import invoke_chain


class PlannerAgent:
    """将用户的原始中文需求字符串解析为结构化的 PlanResult。"""

    def run(
        self,
        user_input: str,
        currency_code: str = "CNY",
        currency_symbol: str = "¥",
    ) -> PlanResult:

        def 调用LLM解析需求() -> PlanResult:
            llm = make_llm(temperature=0)
            prompt = ChatPromptTemplate.from_messages([
                (
                    "system",
                    f"You are a PC build planner. The user communicates in Chinese. "
                    f"The budget currency is {currency_code} ({currency_symbol}). "
                    f"Store the budget as a number in {currency_code} — do NOT convert to USD. "
                    "All text fields (use_case, constraints) must be in Chinese. "
                    "Return only valid JSON.",
                ),
                (
                    "human",
                    f"""
用户需求：{{user_input}}

提取配置规划。JSON 中的 budget 数值必须使用 {currency_code}（{currency_symbol}）。
示例：用户说"预算5000元"且货币为 CNY → budget = 5000。

只返回 JSON：
{{{{
  "budget": 5000,
  "use_case": "Gaming | Editing | AI/ML | Office | General",
  "target_resolution": "1080p | 1440p | 4K | none",
  "fps_target": "60Hz | 144Hz | 165Hz | 240Hz | none",
  "form_factor": "ATX | mATX | ITX | any",
  "priorities": ["GPU", "CPU", "RAM"],
  "budget_tier": "entry | value | mainstream | high_end | enthusiast",
  "procurement_strategy": "描述性能、安全和经济类别的采购原则",
  "budget_allocation": {{{{
    "CPU": 0.18, "GPU": 0.38, "Motherboard": 0.10,
    "RAM": 0.08, "Storage": 0.08, "PSU": 0.07,
    "Case": 0.06, "Cooling": 0.03, "Fans": 0.02
  }}}},
  "constraints": ["插槽兼容性", "电源余量"]
}}}}

规划原则：
- 根据用途、预算范围和明确需求确定优先级
- 性能类别在边际收益显著的地方重点投入
- 主板和电源为安全类别：优先保障兼容性和余量
- 机箱、散热、风扇为经济类别，除非用户特别强调
- budget_allocation 总和应约等于 1.0
- 使用占比和采购原则，不要填写固定价格
""",
                ),
            ])

            chain = prompt | llm | StrOutputParser()
            raw = invoke_chain(chain, {"user_input": user_input}, "planner")
            return PlanResult(**extract_json(raw))

        def 使用备用规划(_: Exception) -> PlanResult:
            return fallback_plan(user_input, currency_code=currency_code)

        return run_with_fallback(调用LLM解析需求, 使用备用规划, "PlannerAgent")
