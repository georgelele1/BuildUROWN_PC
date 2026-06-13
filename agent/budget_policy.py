"""Use-case and budget-tier driven procurement policy."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import re

from .models import CATEGORIES, PlanResult


@dataclass(frozen=True)
class BuildPolicy:
    profile: str
    budget_tier: str
    performance_categories: tuple[str, ...]
    safety_categories: tuple[str, ...]
    economy_categories: tuple[str, ...]
    target_shares: dict[str, float]
    maximum_shares: dict[str, float]
    selection_modes: dict[str, str]
    allow_discrete_gpu: bool
    target_budget_range: tuple[float, float]
    psu_headroom_ratio: float

    def model_dump(self) -> dict:
        return asdict(self)


_PROFILE_ALLOCATIONS = {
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

_PERFORMANCE = {
    "office_igpu": ("CPU", "Storage", "RAM"),
    "gaming": ("GPU", "CPU"),
    "creator": ("CPU", "GPU", "RAM", "Storage"),
    "ai_ml": ("GPU", "RAM", "CPU", "Storage"),
    "general": ("CPU", "GPU", "RAM", "Storage"),
}

_TIER_GPU_ADJUSTMENT = {
    "entry": -0.06,
    "value": -0.03,
    "mainstream": 0.00,
    "high_end": 0.04,
    "enthusiast": 0.07,
}


def apply_budget_policy(
    plan: PlanResult,
    user_input: str,
    exchange_rate: float = 7.25,
) -> tuple[PlanResult, BuildPolicy]:
    profile = _detect_profile(plan, user_input)
    tier = _budget_tier(plan.budget, exchange_rate)
    shares = dict(_PROFILE_ALLOCATIONS[profile])
    _adjust_for_tier(shares, profile, tier)
    shares = _normalise_shares(shares)

    performance = _PERFORMANCE[profile]
    safety = ("Motherboard", "PSU")
    economy = tuple(
        category
        for category in ("Case", "Cooling", "Fans")
        if category not in performance
    )
    maximum_shares = {
        category: round(
            share * (
                1.30 if category in performance
                else 1.35 if category in safety
                else 1.10
            ),
            4,
        )
        for category, share in shares.items()
    }
    selection_modes = {
        category: (
            "performance_value"
            if category in performance
            else "safety_value"
            if category in safety
            else "minimum_adequate"
        )
        for category in CATEGORIES
    }
    policy = BuildPolicy(
        profile=profile,
        budget_tier=tier,
        performance_categories=performance,
        safety_categories=safety,
        economy_categories=economy,
        target_shares=shares,
        maximum_shares=maximum_shares,
        selection_modes=selection_modes,
        allow_discrete_gpu=profile != "office_igpu",
        target_budget_range=_target_budget_range(tier),
        psu_headroom_ratio=1.35 if profile in ("gaming", "ai_ml") else 1.30,
    )
    updated = plan.model_copy(
        update={
            "priorities": list(performance + safety + economy),
            "budget_allocation": shares,
            "budget_tier": tier,
            "procurement_strategy": _strategy_text(policy),
            "requirement_confidence": _requirement_confidence(plan, user_input),
            "missing_requirements": _missing_requirements(plan, user_input),
            "category_price_ranges": _category_price_ranges(
                plan.budget,
                shares,
                maximum_shares,
            ),
        }
    )
    updated.requires_clarification = bool(updated.missing_requirements)
    return updated, policy


def _category_price_ranges(
    budget: float,
    target_shares: dict[str, float],
    maximum_shares: dict[str, float],
) -> dict[str, dict[str, float]]:
    ranges: dict[str, dict[str, float]] = {}
    for category in CATEGORIES:
        target = budget * target_shares.get(category, 0)
        maximum = budget * maximum_shares.get(category, 0)
        ranges[category] = {
            "min": round(target * 0.72, 2),
            "target": round(target, 2),
            "max": round(maximum, 2),
            "stretch": round(maximum * 1.10, 2),
        }
    return ranges


def _requirement_confidence(
    plan: PlanResult,
    user_input: str,
) -> dict[str, float]:
    text = user_input.lower()
    has_budget = bool(re.search(r"(预算|budget|[$¥￥€£])\s*[:：]?\s*\d+", text))
    has_use_case = any(
        keyword in text
        for keyword in (
            "游戏", "gaming", "game", "办公", "office", "剪辑", "editing",
            "渲染", "render", "ai", "机器学习", "训练", "workstation",
        )
    )
    has_resolution = bool(re.search(r"\b(1080p|1440p|2k|4k)\b", text))
    has_form_factor = any(
        keyword in text
        for keyword in ("atx", "matx", "m-atx", "itx", "全塔", "中塔", "小机箱")
    )
    values = {
        "budget": 1.0 if has_budget else 0.35,
        "use_case": 0.95 if has_use_case else 0.45,
        "target_resolution": 0.95 if has_resolution else 0.50,
        "form_factor": 0.90 if has_form_factor else 0.55,
    }
    values["overall"] = round(sum(values.values()) / len(values), 2)
    return values


def _missing_requirements(plan: PlanResult, user_input: str) -> list[str]:
    confidence = _requirement_confidence(plan, user_input)
    missing = [
        field
        for field in ("budget", "use_case")
        if confidence[field] < 0.60
    ]
    use_case = plan.use_case.lower()
    if (
        any(word in use_case for word in ("游戏", "gaming", "game"))
        and confidence["target_resolution"] < 0.60
    ):
        missing.append("target_resolution")
    return missing


def _detect_profile(plan: PlanResult, user_input: str) -> str:
    text = f"{user_input} {plan.use_case} {' '.join(plan.constraints)}".lower()
    integrated_gpu = any(
        word in text
        for word in ("核显", "集成显卡", "没有显卡", "无独显", "no gpu", "igpu")
    )
    if integrated_gpu and any(word in text for word in ("办公", "office", "文档", "会议")):
        return "office_igpu"
    if any(word in text for word in ("ai", "机器学习", "训练", "cuda", "deep learning")):
        return "ai_ml"
    if any(word in text for word in ("剪辑", "渲染", "创作", "editing", "creator")):
        return "creator"
    if any(word in text for word in ("游戏", "电竞", "gaming", "game")):
        return "gaming"
    return "general"


def _budget_tier(budget: float, exchange_rate: float) -> str:
    usd_budget = budget / exchange_rate if exchange_rate > 0 else budget
    if usd_budget < 700:
        return "entry"
    if usd_budget < 1200:
        return "value"
    if usd_budget < 2200:
        return "mainstream"
    if usd_budget < 4000:
        return "high_end"
    return "enthusiast"


def _adjust_for_tier(
    shares: dict[str, float],
    profile: str,
    tier: str,
) -> None:
    if profile not in ("gaming", "general"):
        return
    adjustment = _TIER_GPU_ADJUSTMENT[tier]
    shares["GPU"] = max(0, shares["GPU"] + adjustment)
    shares["CPU"] = max(0.10, shares["CPU"] - adjustment * 0.55)
    shares["Case"] = max(0.02, shares["Case"] - adjustment * 0.20)
    shares["Fans"] = max(0.00, shares["Fans"] - adjustment * 0.10)


def _normalise_shares(shares: dict[str, float]) -> dict[str, float]:
    total = sum(shares.values())
    return {
        category: round(shares.get(category, 0) / total, 4)
        for category in CATEGORIES
    }


def _target_budget_range(tier: str) -> tuple[float, float]:
    return {
        "entry": (0.82, 0.94),
        "value": (0.86, 0.96),
        "mainstream": (0.88, 0.98),
        "high_end": (0.90, 1.00),
        "enthusiast": (0.90, 1.00),
    }[tier]


def _strategy_text(policy: BuildPolicy) -> str:
    return (
        f"{policy.profile}/{policy.budget_tier}: "
        f"性能投入优先 {', '.join(policy.performance_categories)}；"
        f"{', '.join(policy.safety_categories)} 满足安全余量后追求性价比；"
        f"{', '.join(policy.economy_categories)} 选择满足约束的最低成本方案。"
    )


def format_policy_context(policy: BuildPolicy) -> str:
    targets = ", ".join(
        f"{category} target={policy.target_shares[category]:.1%} "
        f"max={policy.maximum_shares[category]:.1%} "
        f"mode={policy.selection_modes[category]}"
        for category in CATEGORIES
    )
    lower, upper = policy.target_budget_range
    return (
        f"Profile={policy.profile}; budget tier={policy.budget_tier}. "
        f"Performance priorities: {', '.join(policy.performance_categories)}. "
        f"Safety categories: {', '.join(policy.safety_categories)}. "
        f"Economy categories: {', '.join(policy.economy_categories)}. "
        f"Category policy: {targets}. "
        f"Target total spend: {lower:.0%}-{upper:.0%} of budget. "
        f"PSU required headroom: {policy.psu_headroom_ratio:.0%}. "
        f"Discrete GPU allowed: {policy.allow_discrete_gpu}. "
        "Do not spend unused budget on cosmetic upgrades with weak marginal value."
    )
