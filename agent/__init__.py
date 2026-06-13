"""
agent/budget_policy.py
基于使用场景和预算档次的采购策略模块。
根据用户输入自动识别使用场景（办公/游戏/创作/AI），并生成各类别的预算分配比例。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .models import CATEGORIES, PlanResult


@dataclass(frozen=True)
class BuildPolicy:
    """一套完整的预算分配与采购策略。"""
    profile: str                              # 使用场景：office_igpu / gaming / creator / ai_ml / general
    budget_tier: str                          # 预算档次：entry / value / mainstream / high_end / enthusiast
    performance_categories: tuple[str, ...]   # 性能优先类别（重点投入）
    safety_categories: tuple[str, ...]        # 安全类别（保障兼容性和稳定性）
    economy_categories: tuple[str, ...]       # 经济类别（满足需求即可）
    target_shares: dict[str, float]           # 各类别目标预算占比
    maximum_shares: dict[str, float]          # 各类别最大预算占比
    selection_modes: dict[str, str]           # 各类别选件模式
    allow_discrete_gpu: bool                  # 是否允许独立显卡
    target_budget_range: tuple[float, float]  # 建议总花费占预算的比例区间
    psu_headroom_ratio: float                 # 电源瓦数安全余量系数

    def model_dump(self) -> dict:
        return asdict(self)


# 各使用场景的默认预算分配比例
_场景预算分配 = {
    "office_igpu": {
        "CPU": 0.28, "GPU": 0.00, "Motherboard": 0.14,
        "RAM": 0.14, "Storage": 0.20, "PSU": 0.09,
        "Case": 0.07, "Cooling": 0.03, "Fans": 0.01,
    },
    "gaming": {
        "CPU": 0.18, "GPU": 0.42, "Motherboard": 0.10,
        "RAM": 0.08, "Storage": 0.08, "PSU": 0.07,
        "Case": 0.04, "Cooling": 0.02, "Fans": 0.01,
    },
    "creator": {
        "CPU": 0.25, "GPU": 0.28, "Motherboard": 0.10,
        "RAM": 0.12, "Storage": 0.12, "PSU": 0.06,
        "Case": 0.03, "Cooling": 0.03, "Fans": 0.01,
    },
    "ai_ml": {
        "CPU": 0.14, "GPU": 0.52, "Motherboard": 0.09,
        "RAM": 0.09, "Storage": 0.07, "PSU": 0.06,
        "Case": 0.02, "Cooling": 0.01, "Fans": 0.00,
    },
    "general": {
        "CPU": 0.23, "GPU": 0.28, "Motherboard": 0.11,
        "RAM": 0.10, "Storage": 0.11, "PSU": 0.07,
        "Case": 0.05, "Cooling": 0.03, "Fans": 0.02,
    },
}

# 各使用场景的性能优先类别
_场景性能优先 = {
    "office_igpu": ("CPU", "Storage", "RAM"),
    "gaming":      ("GPU", "CPU"),
    "creator":     ("CPU", "GPU", "RAM", "Storage"),
    "ai_ml":       ("GPU", "RAM", "CPU", "Storage"),
    "general":     ("CPU", "GPU", "RAM", "Storage"),
}

# 不同预算档次对 GPU 分配的调整幅度（gaming / general 场景有效）
_档次GPU调整 = {
    "entry":       -0.06,
    "value":       -0.03,
    "mainstream":   0.00,
    "high_end":     0.04,
    "enthusiast":   0.07,
}


def apply_budget_policy(
    plan: PlanResult,
    user_input: str,
    exchange_rate: float = 7.25,
) -> tuple[PlanResult, BuildPolicy]:
    """
    根据用户输入和规划结果生成采购策略，并将策略写回 PlanResult。
    返回更新后的 PlanResult 和 BuildPolicy。
    """
    profile = _识别使用场景(plan, user_input)
    tier = _判断预算档次(plan.budget, exchange_rate)

    # 计算调整后的预算分配比例
    shares = dict(_场景预算分配[profile])
    _按档次调整GPU比例(shares, profile, tier)
    shares = _归一化分配(shares)

    # 确定各类别的角色
    performance = _场景性能优先[profile]
    safety = ("Motherboard", "PSU")
    economy = tuple(c for c in ("Case", "Cooling", "Fans") if c not in performance)

    # 计算各类别最大允许占比
    maximum_shares = _计算最大占比(shares, performance, safety)

    # 确定各类别的选件模式
    selection_modes = _确定选件模式(performance, safety)

    policy = BuildPolicy(
        profile=profile,
        budget_tier=tier,
        performance_categories=performance,
        safety_categories=safety,
        economy_categories=economy,
        target_shares=shares,
        maximum_shares=maximum_shares,
        selection_modes=selection_modes,
        allow_discrete_gpu=(profile != "office_igpu"),
        target_budget_range=_目标花费区间(tier),
        psu_headroom_ratio=1.35 if profile in ("gaming", "ai_ml") else 1.30,
    )

    updated_plan = plan.model_copy(update={
        "priorities": list(performance + safety + economy),
        "budget_allocation": shares,
        "budget_tier": tier,
        "procurement_strategy": _生成策略说明(policy),
    })

    return updated_plan, policy


def format_policy_context(policy: BuildPolicy) -> str:
    """将策略格式化为注入 LLM 提示词的文本块。"""
    类别明细 = ", ".join(
        f"{cat} target={policy.target_shares[cat]:.1%} "
        f"max={policy.maximum_shares[cat]:.1%} "
        f"mode={policy.selection_modes[cat]}"
        for cat in CATEGORIES
    )
    lower, upper = policy.target_budget_range
    return (
        f"Profile={policy.profile}; budget tier={policy.budget_tier}. "
        f"Performance priorities: {', '.join(policy.performance_categories)}. "
        f"Safety categories: {', '.join(policy.safety_categories)}. "
        f"Economy categories: {', '.join(policy.economy_categories)}. "
        f"Category policy: {类别明细}. "
        f"Target total spend: {lower:.0%}-{upper:.0%} of budget. "
        f"PSU required headroom: {policy.psu_headroom_ratio:.0%}. "
        f"Discrete GPU allowed: {policy.allow_discrete_gpu}. "
        "Do not spend unused budget on cosmetic upgrades with weak marginal value."
    )


# ──────────────────────────────────────────────
# 内部辅助函数
# ──────────────────────────────────────────────

def _识别使用场景(plan: PlanResult, user_input: str) -> str:
    """从用户输入和规划结果中识别使用场景。"""
    text = f"{user_input} {plan.use_case} {' '.join(plan.constraints)}".lower()

    # 核显办公：同时包含"无独显"和"办公"关键词
    无独显 = any(w in text for w in ("核显", "集成显卡", "没有显卡", "无独显", "no gpu", "igpu"))
    办公用途 = any(w in text for w in ("办公", "office", "文档", "会议"))
    if 无独显 and 办公用途:
        return "office_igpu"

    if any(w in text for w in ("ai", "机器学习", "训练", "cuda", "deep learning")):
        return "ai_ml"
    if any(w in text for w in ("剪辑", "渲染", "创作", "editing", "creator")):
        return "creator"
    if any(w in text for w in ("游戏", "电竞", "gaming", "game")):
        return "gaming"
    return "general"


def _判断预算档次(budget: float, exchange_rate: float) -> str:
    """将预算金额换算为 USD 并判断所属档次。"""
    usd = budget / exchange_rate if exchange_rate > 0 else budget
    if usd < 700:    return "entry"
    if usd < 1200:   return "value"
    if usd < 2200:   return "mainstream"
    if usd < 4000:   return "high_end"
    return "enthusiast"


def _按档次调整GPU比例(shares: dict[str, float], profile: str, tier: str) -> None:
    """针对 gaming / general 场景，按预算档次微调 GPU 和其他类别的比例。"""
    if profile not in ("gaming", "general"):
        return
    adj = _档次GPU调整[tier]
    shares["GPU"]  = max(0,    shares["GPU"]  + adj)
    shares["CPU"]  = max(0.10, shares["CPU"]  - adj * 0.55)
    shares["Case"] = max(0.02, shares["Case"] - adj * 0.20)
    shares["Fans"] = max(0.00, shares["Fans"] - adj * 0.10)


def _归一化分配(shares: dict[str, float]) -> dict[str, float]:
    """将各类别占比归一化，使总和为 1.0。"""
    total = sum(shares.values())
    return {
        cat: round(shares.get(cat, 0) / total, 4)
        for cat in CATEGORIES
    }


def _计算最大占比(
    shares: dict[str, float],
    performance: tuple[str, ...],
    safety: tuple[str, ...],
) -> dict[str, float]:
    """根据类别角色计算各类别的最大允许预算占比。"""
    结果 = {}
    for cat, share in shares.items():
        if cat in performance:
            系数 = 1.30   # 性能类别允许 30% 弹性
        elif cat in safety:
            系数 = 1.35   # 安全类别允许 35% 弹性
        else:
            系数 = 1.10   # 经济类别只允许 10% 弹性
        结果[cat] = round(share * 系数, 4)
    return 结果


def _确定选件模式(
    performance: tuple[str, ...],
    safety: tuple[str, ...],
) -> dict[str, str]:
    """为每个类别分配选件模式。"""
    结果 = {}
    for cat in CATEGORIES:
        if cat in performance:
            结果[cat] = "performance_value"
        elif cat in safety:
            结果[cat] = "safety_value"
        else:
            结果[cat] = "minimum_adequate"
    return 结果


def _目标花费区间(tier: str) -> tuple[float, float]:
    """返回各档次建议的总花费占预算比例区间。"""
    区间表 = {
        "entry":       (0.82, 0.94),
        "value":       (0.86, 0.96),
        "mainstream":  (0.88, 0.98),
        "high_end":    (0.90, 1.00),
        "enthusiast":  (0.90, 1.00),
    }
    return 区间表[tier]


def _生成策略说明(policy: BuildPolicy) -> str:
    """生成人类可读的采购策略摘要。"""
    return (
        f"{policy.profile}/{policy.budget_tier}: "
        f"性能投入优先 {', '.join(policy.performance_categories)}；"
        f"{', '.join(policy.safety_categories)} 满足安全余量后追求性价比；"
        f"{', '.join(policy.economy_categories)} 选择满足约束的最低成本方案。"
    )


# Public package exports used by main.py and external callers.
from .agents import (  # noqa: E402,F401
    EvaluatorAgent,
    ImagePromptAgent,
    OpenAIImageAgent,
    PCBuildAgent,
    PlannerAgent,
    VisualAgent,
)
from .chains import _LANGCHAIN_AVAILABLE  # noqa: E402,F401
from .harness import run_harness  # noqa: E402,F401
from .memory import (  # noqa: E402,F401
    export_all_csv,
    export_record_json,
    find_similar_builds,
    format_memory_context,
    get_stats,
    load_all_records,
    make_record,
    save_record,
)
from .models import (  # noqa: E402,F401
    BuildRecord,
    BuildResult,
    CurrencyCheckResult,
    EvalResult,
    HarnessResult,
    ImageCheckResult,
    PartsCheckResult,
)
from .refine import RefineAgent, RefineResult  # noqa: E402,F401
from .workflow import PCBuilderWorkflow, WorkflowState  # noqa: E402,F401
from .tools import (  # noqa: E402,F401
    PC_BUILDER_TOOLS,
    check_compatibility,
    search_build_history,
    search_products,
    verify_prices,
)
