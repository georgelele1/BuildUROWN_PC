"""Structured tools used by the PC Builder workflow.

Each capability has a Python-native function for efficient internal use and a
LangChain tool wrapper for future model-directed tool calling.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List

from langchain_core.tools import tool

from .budget_policy import BuildPolicy
from .memory import find_similar_builds
from .models import BuildRecord, BuildResult, PlanResult
from .product_catalog import ProductCandidate, ProductCatalog

VALIDATION_RULESET = {
    "version": "2026.06",
    "last_verified": "2026-06-12",
    "checks": ("cpu_socket", "ram_ddr", "psu_headroom", "form_factor", "budget"),
}


@dataclass(frozen=True)
class ProductSearchResult:
    candidates: dict[str, list[ProductCandidate]]
    context: str
    stats: dict[str, Any]


@dataclass(frozen=True)
class HistorySearchResult:
    records: list[BuildRecord]
    context: str


def search_products(
    plan: PlanResult,
    currency_code: str,
    exchange_rate: float,
    db_path: Path,
    csv_dir: Path,
    policy: BuildPolicy | None = None,
    per_category: int = 2,
) -> ProductSearchResult:
    """Search the local catalog and return a token-efficient candidate context."""
    catalog = ProductCatalog(db_path, sorted(csv_dir.glob("*.csv")))
    candidates = catalog.search_for_plan(
        plan,
        currency_code=currency_code,
        exchange_rate=exchange_rate,
        per_category=max(1, min(per_category, 5)),
        policy=policy,
    )
    stats = {
        "total_products": catalog.count(),
        "candidate_count": sum(len(items) for items in candidates.values()),
        "covered_categories": sum(bool(items) for items in candidates.values()),
        "missing_categories": [
            category for category, items in candidates.items() if not items
        ],
    }
    return ProductSearchResult(
        candidates=candidates,
        context=_compact_product_context(candidates, plan),
        stats=stats,
    )


def validate_build_candidate(
    plan: PlanResult,
    build: BuildResult,
    candidates: dict[str, list[ProductCandidate]],
    user_input: str = "",
    external_verifier: Callable[[Any], dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """Validate provenance, local price evidence, compatibility, and budget."""
    provenance = _verify_product_provenance(
        build,
        candidates,
        external_verifier=external_verifier,
    )
    compatibility = check_compatibility(plan, build, user_input)
    issues = [*provenance["issues"], *compatibility["issues"]]
    warnings = [*provenance["warnings"], *compatibility["warnings"]]
    if plan.missing_requirements:
        warnings.append(
            "需求信息不完整：" + ", ".join(plan.missing_requirements)
            + "；结果按默认假设生成。"
        )
    return {
        "passed": not issues,
        "complete": provenance["complete"] and compatibility["complete"],
        "issues": issues,
        "warnings": warnings,
        "product_checks": provenance["checks"],
        "compatibility": compatibility,
        "ruleset": VALIDATION_RULESET,
    }


def search_build_history(
    user_input: str,
    plan: PlanResult,
    currency_code: str,
    db_path: Path,
    top_n: int = 2,
) -> HistorySearchResult:
    """Retrieve a small set of relevant builds and compact their prompt context."""
    records = find_similar_builds(
        user_input,
        plan,
        currency_code=currency_code,
        top_n=max(1, min(top_n, 3)),
        db_path=db_path,
    )
    return HistorySearchResult(records=records, context=_compact_history_context(records))


def check_compatibility(
    plan: PlanResult,
    build: BuildResult,
    user_input: str = "",
) -> dict[str, Any]:
    """Run deterministic socket, DDR, PSU, form-factor, and budget checks."""
    components = {component.category: component for component in build.components}
    issues: list[str] = []
    warnings: list[str] = []
    checks: dict[str, dict[str, Any]] = {}

    cpu = components.get("CPU")
    motherboard = components.get("Motherboard")
    ram = components.get("RAM")
    psu = components.get("PSU")
    case = components.get("Case")
    gpu = components.get("GPU")

    cpu_socket = _extract_socket(_component_text(cpu))
    board_socket = _extract_socket(_component_text(motherboard))
    socket_known = bool(cpu_socket and board_socket)
    socket_passed = not socket_known or cpu_socket == board_socket
    if not socket_passed:
        issues.append(f"CPU 插槽 {cpu_socket} 与主板插槽 {board_socket} 不兼容。")
    checks["cpu_socket"] = {
        "pass": socket_passed,
        "known": socket_known,
        "note": (
            f"{cpu_socket} ↔ {board_socket}"
            if socket_known
            else "缺少可解析的 CPU 或主板插槽信息"
        ),
    }

    ram_ddr = _extract_ddr(_component_text(ram))
    board_ddr = _extract_ddr(_component_text(motherboard))
    ddr_known = bool(ram_ddr and board_ddr)
    ddr_passed = not ddr_known or ram_ddr == board_ddr
    if not ddr_passed:
        issues.append(f"内存为 {ram_ddr}，但主板支持 {board_ddr}。")
    checks["ram_ddr"] = {
        "pass": ddr_passed,
        "known": ddr_known,
        "note": (
            f"{ram_ddr} ↔ {board_ddr}"
            if ddr_known
            else "缺少可解析的内存或主板 DDR 信息"
        ),
    }

    cpu_power = _extract_power(_component_text(cpu))
    gpu_power = _extract_power(_component_text(gpu))
    psu_power = _extract_psu_power(_component_text(psu))
    power_known = bool(psu_power and (cpu_power or gpu_power))
    required_power = round((cpu_power + gpu_power) * 1.25, 1)
    power_passed = not power_known or psu_power >= required_power
    if not power_passed:
        issues.append(
            f"电源余量不足：CPU/GPU 估算功耗 {cpu_power + gpu_power:.0f}W，"
            f"含 25% 余量需 {required_power:.0f}W，但电源仅 {psu_power:.0f}W。"
        )
    checks["psu_headroom"] = {
        "pass": power_passed,
        "known": power_known,
        "note": (
            f"({cpu_power:.0f}W + {gpu_power:.0f}W) × 1.25 = "
            f"{required_power:.0f}W ≤ {psu_power:.0f}W"
            if power_known
            else "缺少可解析的 CPU/GPU 功耗或电源瓦数"
        ),
    }

    board_form = _extract_form_factor(_component_text(motherboard))
    case_form = _extract_form_factor(_component_text(case))
    form_known = bool(board_form and case_form)
    form_passed = not form_known or _case_supports(case_form, board_form)
    if not form_passed:
        issues.append(f"机箱规格 {case_form} 无法容纳 {board_form} 主板。")
    checks["form_factor"] = {
        "pass": form_passed,
        "known": form_known,
        "note": (
            f"{board_form} 主板 ↔ {case_form} 机箱"
            if form_known
            else "缺少可解析的主板或机箱尺寸信息"
        ),
    }

    budget_passed = build.total_price <= plan.budget * 1.08
    if not budget_passed:
        issues.append(
            f"总价 {build.total_price:,.0f} 超出预算 {plan.budget:,.0f} 的 108%。"
        )
    checks["budget"] = {
        "pass": budget_passed,
        "known": True,
        "note": f"{build.total_price:,.0f} / {plan.budget:,.0f}",
    }

    unknown_checks = [
        name for name, result in checks.items() if not result.get("known", False)
    ]
    if unknown_checks:
        warnings.append(f"以下检查缺少结构化规格：{', '.join(unknown_checks)}。")

    return {
        "passed": not issues,
        "complete": not unknown_checks,
        "issues": issues,
        "warnings": warnings,
        "checks": checks,
        "user_input": user_input,
    }


def verify_prices(
    build: BuildResult,
    currency_code: str,
    currency_symbol: str,
    exchange_rate: float,
    reference_candidates: Dict[str, List[Any]] | None = None,
):
    """Verify build prices using local evidence before any LLM estimation."""
    from .harness import CurrencyChecker

    return CurrencyChecker().run(
        build,
        currency_code=currency_code,
        currency_symbol=currency_symbol,
        exchange_rate=exchange_rate,
        reference_candidates=reference_candidates,
    )


@tool("search_products")
def search_products_tool(
    plan_json: str,
    currency_code: str,
    exchange_rate: float,
    db_path: str,
    csv_dir: str,
    per_category: int = 2,
) -> str:
    """Search the local PC product catalog with budget and compatibility filters."""
    result = search_products(
        PlanResult.model_validate_json(plan_json),
        currency_code,
        exchange_rate,
        Path(db_path),
        Path(csv_dir),
        per_category=per_category,
    )
    return result.context


@tool("check_compatibility")
def check_compatibility_tool(
    plan_json: str,
    build_json: str,
    user_input: str = "",
) -> str:
    """Check CPU socket, RAM DDR, PSU headroom, form factor, and budget."""
    result = check_compatibility(
        PlanResult.model_validate_json(plan_json),
        BuildResult.model_validate_json(build_json),
        user_input,
    )
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))


@tool("verify_prices")
def verify_prices_tool(
    build_json: str,
    currency_code: str,
    currency_symbol: str,
    exchange_rate: float,
    candidates_json: str = "{}",
) -> str:
    """Verify component prices against local candidates and fallback estimates."""
    result = verify_prices(
        BuildResult.model_validate_json(build_json),
        currency_code,
        currency_symbol,
        exchange_rate,
        json.loads(candidates_json),
    )
    return result.model_dump_json()


@tool("search_build_history")
def search_build_history_tool(
    user_input: str,
    plan_json: str,
    currency_code: str,
    db_path: str,
    top_n: int = 2,
) -> str:
    """Retrieve compact summaries of similar historical PC builds."""
    result = search_build_history(
        user_input,
        PlanResult.model_validate_json(plan_json),
        currency_code,
        Path(db_path),
        top_n,
    )
    return result.context


PC_BUILDER_TOOLS = [
    search_products_tool,
    check_compatibility_tool,
    verify_prices_tool,
    search_build_history_tool,
]


def _compact_product_context(
    candidates: dict[str, list[ProductCandidate]],
    plan: PlanResult | None = None,
) -> str:
    compact = {
        category: [
            {
                "id": item.product_id,
                "brand": item.brand,
                "model": item.model,
                "price": item.price,
                "range": [item.price_min, item.price_max],
                "specs": item.specs,
                "socket": item.socket,
                "ram_type": item.ram_type,
                "form_factor": item.form_factor,
                "power_w": item.power_w,
                "source_status": "local_verified",
            }
            for item in items
        ]
        for category, items in candidates.items()
        if items
    }
    if not compact:
        return ""
    price_ranges = plan.category_price_ranges if plan else {}
    return (
        "优先选择本地候选，也可提出更合适的外部型号。外部型号必须提供精确品牌、"
        "型号和 evidence_url，并标记 source_status=external_unverified；未验证产品"
        "不能作为最终推荐。不得修改本地候选的型号和参考价格。\n"
        + json.dumps(
            {"price_ranges": price_ranges, "candidates": compact},
            ensure_ascii=False,
            separators=(",", ":"),
        )
    )


def _verify_product_provenance(
    build: BuildResult,
    candidates: dict[str, list[ProductCandidate]],
    external_verifier: Callable[[Any], dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    issues: list[str] = []
    warnings: list[str] = []
    checks: list[dict[str, Any]] = []

    for component in build.components:
        available = candidates.get(component.category, [])
        match = _match_candidate(component, available)
        if match:
            component.product_id = match.product_id
            component.source_status = "local_verified"
            component.evidence_url = match.source_url
            price_ok = match.price_min <= component.price <= match.price_max
            if not price_ok:
                issues.append(
                    f"{component.category} {component.name} 单价 {component.price:,.0f} "
                    f"不在本地价格区间 {match.price_min:,.0f}-{match.price_max:,.0f} 内。"
                )
            checks.append({
                "category": component.category,
                "name": component.name,
                "status": "local_verified",
                "price_pass": price_ok,
                "product_id": match.product_id,
            })
            continue

        external_result = None
        if external_verifier:
            try:
                external_result = external_verifier(component)
            except Exception as exc:
                warnings.append(
                    f"{component.category} {component.name} 外部核验不可用：{exc}"
                )
        if external_result and external_result.get("verified"):
            price_min = float(external_result.get("price_min", component.price))
            price_max = float(external_result.get("price_max", component.price))
            price_ok = price_min <= component.price <= price_max
            component.product_id = str(external_result.get("product_id", ""))
            component.source_status = "external_verified"
            component.evidence_url = str(external_result.get("source_url", ""))
            if not price_ok:
                issues.append(
                    f"{component.category} {component.name} 单价 {component.price:,.0f} "
                    f"不在外部核验区间 {price_min:,.0f}-{price_max:,.0f} 内。"
                )
            checks.append({
                "category": component.category,
                "name": component.name,
                "status": "external_verified",
                "price_pass": price_ok,
                "product_id": component.product_id,
                "evidence_url": component.evidence_url,
                "verified_at": external_result.get("verified_at", ""),
            })
            continue

        component.source_status = "external_unverified"
        message = f"{component.category} {component.name} 没有可核验的产品型号与价格来源。"
        if available:
            issues.append(message)
        else:
            warnings.append(message)
        checks.append({
            "category": component.category,
            "name": component.name,
            "status": "external_unverified",
            "price_pass": False,
        })

    return {
        "complete": all(check["status"] != "external_unverified" for check in checks),
        "issues": issues,
        "warnings": warnings,
        "checks": checks,
    }


def _match_candidate(
    component: Any,
    candidates: list[ProductCandidate],
) -> ProductCandidate | None:
    product_id = str(getattr(component, "product_id", "")).strip().lower()
    if product_id:
        for candidate in candidates:
            if candidate.product_id.lower() == product_id:
                return candidate

    component_name = _normalise_product_name(
        f"{getattr(component, 'brand', '')} {getattr(component, 'name', '')}"
    )
    for candidate in candidates:
        candidate_name = _normalise_product_name(f"{candidate.brand} {candidate.model}")
        if component_name == candidate_name:
            return candidate
    return None


def _normalise_product_name(value: str) -> str:
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", value.lower())


def _compact_history_context(records: list[BuildRecord]) -> str:
    if not records:
        return ""
    summaries = []
    key_categories = {"CPU", "GPU", "RAM", "Storage", "Motherboard"}
    for record in records:
        summaries.append({
            "use_case": record.use_case_key,
            "budget": record.plan.budget,
            "total": record.build.total_price,
            "score": record.eval_score,
            "components": [
                {
                    "category": component.category,
                    "model": f"{component.brand} {component.name}",
                    "line_total": component.line_total,
                }
                for component in record.build.components
                if component.category in key_categories
            ],
        })
    return (
        "历史配置仅作价格和选型参考，不得覆盖当前约束：\n"
        + json.dumps(summaries, ensure_ascii=False, separators=(",", ":"))
    )


def _component_text(component: Any) -> str:
    if component is None:
        return ""
    return " ".join(
        str(value or "")
        for value in (
            getattr(component, "brand", ""),
            getattr(component, "name", ""),
            getattr(component, "specs", ""),
            getattr(component, "compatibility_notes", ""),
        )
    )


def _extract_socket(text: str) -> str:
    match = re.search(r"\b(AM[45]|LGA\s*\d{4}|TRX40|sTRX4|sTR5)\b", text, re.I)
    return re.sub(r"\s+", "", match.group(1)).upper() if match else ""


def _extract_ddr(text: str) -> str:
    match = re.search(r"\bDDR\s*([345])\b", text, re.I)
    return f"DDR{match.group(1)}" if match else ""


def _extract_power(text: str) -> float:
    patterns = (
        r"(?:TDP|TBP|功耗|power)\D{0,12}(\d{2,4})\s*W",
        r"\b(\d{2,4})\s*W\b",
    )
    for pattern in patterns:
        match = re.search(pattern, text, re.I)
        if match:
            return float(match.group(1))
    return 0.0


def _extract_psu_power(text: str) -> float:
    values = [int(value) for value in re.findall(r"\b(\d{3,4})\s*W\b", text, re.I)]
    return float(max(values)) if values else 0.0


def _extract_form_factor(text: str) -> str:
    normalized = text.lower().replace("-", "")
    if re.search(r"\b(?:mini\s*)?itx\b", normalized):
        return "ITX"
    if re.search(r"\b(?:micro\s*atx|matx)\b", normalized):
        return "mATX"
    if re.search(r"\beatx\b", normalized):
        return "EATX"
    if re.search(r"\batx\b", normalized):
        return "ATX"
    return ""


def _case_supports(case_form: str, board_form: str) -> bool:
    capacity = {"ITX": 1, "mATX": 2, "ATX": 3, "EATX": 4}
    return capacity.get(case_form, 0) >= capacity.get(board_form, 0)
