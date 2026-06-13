"""
agent/harness.py
流水线后置验证模块，包含三个独立检查器：

1. CurrencyChecker  — 验证配件价格是否符合真实市场行情
2. PartsChecker     — 验证配件完整性和用户需求覆盖情况
3. ImageChecker     — 验证生成图像是否符合配置规格
"""

from __future__ import annotations

import base64
import json
import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List

from .chains import (
    _LANGCHAIN_AVAILABLE,
    ChatPromptTemplate,
    StrOutputParser,
    extract_json,
    make_llm,
    run_with_fallback,
)
from .models import (
    CATEGORIES,
    BuildResult,
    CurrencyCheckResult,
    EvalResult,
    HarnessResult,
    ImageCheckResult,
    PartsCheckResult,
    PlanResult,
)
from .usage import invoke_chain, record_external_usage

logger = logging.getLogger(__name__)

# 支持的货币：货币代码 → (符号, 近似USD汇率, 市场描述)
SUPPORTED_CURRENCIES: Dict[str, tuple[str, float, str]] = {
    "USD": ("$",   1.0,    "US retailers (Newegg, Amazon, Best Buy, Micro Center)"),
    "CNY": ("¥",   7.25,   "中国零售商（京东、淘宝、天猫）"),
    "EUR": ("€",   0.92,   "European retailers (Amazon.de, Alternate, Mindfactory)"),
    "GBP": ("£",   0.79,   "UK retailers (Amazon.co.uk, Scan, Overclockers)"),
    "JPY": ("¥",   149.0,  "日本の小売店（Amazon.co.jp、ヨドバシカメラ）"),
    "KRW": ("₩",   1320.0, "한국 소매점 (쿠팡, 다나와)"),
    "TWD": ("NT$", 31.0,   "台灣零售商（PChome、蝦皮）"),
    "AUD": ("A$",  1.53,   "Australian retailers (Mwave, Scorptec, Amazon.com.au)"),
}


def _标准化产品名(value: str) -> str:
    """去除空格和特殊字符，转小写，用于名称匹配。"""
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def _取候选字段(candidate: Any, field: str, default: Any = "") -> Any:
    """兼容 dict 和对象两种格式，安全取字段值。"""
    if isinstance(candidate, dict):
        return candidate.get(field, default)
    return getattr(candidate, field, default)


def _解析内存布局(*values: str) -> Dict[str, Any]:
    """Parse RAM module count, per-module capacity, DDR generation, and speed."""
    text = " ".join(str(value or "") for value in values)
    compact = re.sub(r"\s+", "", text).lower()

    layout_match = re.search(r"(\d+)\s*[x×*]\s*(\d+)\s*gb", compact)
    reversed_match = re.search(r"(\d+)\s*gb\s*[x×*]\s*(\d+)", compact)
    chinese_match = re.search(r"(\d+)\s*条\s*[x×*]?\s*(\d+)\s*gb", compact)

    module_count = 0
    module_capacity_gb = 0
    if layout_match:
        module_count = int(layout_match.group(1))
        module_capacity_gb = int(layout_match.group(2))
    elif reversed_match:
        module_capacity_gb = int(reversed_match.group(1))
        module_count = int(reversed_match.group(2))
    elif chinese_match:
        module_count = int(chinese_match.group(1))
        module_capacity_gb = int(chinese_match.group(2))

    total_capacity_gb = (
        module_count * module_capacity_gb
        if module_count and module_capacity_gb
        else 0
    )
    stated_capacities = [
        int(value)
        for value in re.findall(r"(?<![x×*\d])(\d+)\s*gb", compact)
    ]
    stated_total_gb = max(stated_capacities, default=0)

    ddr_match = re.search(r"\bddr\s*([345])\b", text, re.I)
    speed_match = re.search(r"\bddr[345][-\s]?(\d{4,5})\b", text, re.I)
    if speed_match is None:
        speed_match = re.search(r"\b(\d{4,5})\s*(?:mhz|mt/?s)\b", text, re.I)

    return {
        "module_count": module_count,
        "module_capacity_gb": module_capacity_gb,
        "total_capacity_gb": total_capacity_gb,
        "stated_total_gb": stated_total_gb,
        "ddr_generation": f"DDR{ddr_match.group(1)}" if ddr_match else "",
        "speed": int(speed_match.group(1)) if speed_match else 0,
        "rgb": "rgb" in compact,
    }


def _内存确定性问题(
    plan: PlanResult,
    build: BuildResult,
    user_input: str,
) -> tuple[List[str], List[str]]:
    """Return RAM consistency/compatibility issues and office-value gaps."""
    compatibility_issues: List[str] = []
    requirement_gaps: List[str] = []
    ram = next((c for c in build.components if c.category == "RAM"), None)
    motherboard = next(
        (c for c in build.components if c.category == "Motherboard"),
        None,
    )
    if ram is None:
        return compatibility_issues, requirement_gaps

    layout = _解析内存布局(ram.name, ram.specs)
    expected_modules = int(layout["module_count"])
    if expected_modules and ram.quantity != expected_modules:
        compatibility_issues.append(
            f"内存规格写明 {expected_modules} 条（{ram.specs}），"
            f"但 quantity={ram.quantity}。RAM 的 quantity 必须表示实际内存条数，"
            "price 必须表示单条价格。"
        )

    calculated_total = int(layout["total_capacity_gb"])
    stated_total = int(layout["stated_total_gb"])
    if calculated_total and stated_total and calculated_total != stated_total:
        compatibility_issues.append(
            f"内存容量描述冲突：条数与单条容量合计 {calculated_total}GB，"
            f"但名称/规格又标为 {stated_total}GB。"
        )

    if motherboard is not None:
        board_layout = _解析内存布局(motherboard.name, motherboard.specs)
        ram_ddr = layout["ddr_generation"]
        board_ddr = board_layout["ddr_generation"]
        if ram_ddr and board_ddr and ram_ddr != board_ddr:
            compatibility_issues.append(
                f"内存代际不兼容：内存为 {ram_ddr}，主板为 {board_ddr}。"
            )

    use_case_text = f"{user_input} {plan.use_case}".lower()
    office_build = any(
        word in use_case_text
        for word in ("办公", "office", "文档", "会议", "word", "excel")
    )
    premium_ddr5 = (
        layout["ddr_generation"] == "DDR5"
        and (layout["rgb"] or int(layout["speed"]) > 5600)
    )
    if office_build and premium_ddr5 and plan.budget_tier in ("entry", "value"):
        requirement_gaps.append(
            "入门/性价比办公配置使用了高频或 RGB DDR5 内存。"
            "除非所选 CPU/主板平台强制要求 DDR5，否则应优先选择价格更低的"
            "非 RGB DDR4/基础 DDR5，并把预算留给容量、SSD 或稳定性。"
        )

    return compatibility_issues, requirement_gaps


def _数据库价格核对(
    build: BuildResult,
    candidates: Dict[str, List[Any]],
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    将配置中的配件与本地数据库候选进行名称匹配和价格比对。
    返回两个列表：已匹配配件的价格核对结果、未匹配配件列表。
    """
    已匹配核对结果: List[Dict[str, Any]] = []
    未匹配配件: List[Dict[str, Any]] = []

    for comp in build.components:
        comp_名称 = _标准化产品名(f"{comp.brand} {comp.name}")

        候选 = next(
            (
                c for c in candidates.get(comp.category, [])
                if _标准化产品名(
                    f"{_取候选字段(c, 'brand')} {_取候选字段(c, 'model')}"
                ) == comp_名称
            ),
            None,
        )

        if 候选 is None:
            未匹配配件.append({
                "category":    comp.category,
                "name":        f"{comp.brand} {comp.name}",
                "quantity":    comp.quantity,
                "unit_price":  comp.price,
                "stated_price": comp.line_total,
            })
            continue

        price_min = float(_取候选字段(候选, "price_min", 0))
        price_max = float(_取候选字段(候选, "price_max", 0))
        reference_price = float(_取候选字段(候选, "price", 0))
        quantity_consistent = True
        package_count = 1

        if comp.category == "RAM":
            component_layout = _解析内存布局(comp.name, comp.specs)
            candidate_layout = _解析内存布局(
                _取候选字段(候选, "model"),
                _取候选字段(候选, "specs"),
            )
            expected_modules = int(component_layout["module_count"])
            package_count = max(int(candidate_layout["module_count"]), 1)
            quantity_consistent = (
                (not expected_modules or comp.quantity == expected_modules)
                and comp.quantity % package_count == 0
            )

        package_quantity = comp.quantity / package_count
        estimated = reference_price * package_quantity
        stated = comp.line_total
        drift = ((stated - estimated) / estimated * 100) if estimated else 0
        range_min = price_min * package_quantity
        range_max = price_max * package_quantity
        in_range = range_min <= stated <= range_max

        已匹配核对结果.append({
            "category":        comp.category,
            "name":            f"{comp.brand} {comp.name}",
            "quantity":        comp.quantity,
            "unit_price":      comp.price,
            "stated_price":    stated,
            "estimated_price": round(estimated, 2),
            "drift_pct":       round(drift, 2),
            "plausible":       in_range and quantity_consistent,
            "quantity_consistent": quantity_consistent,
            "reference_package_count": package_count,
            "note": (
                f"本地数据库价格区间验证（{range_min:,.0f}-{range_max:,.0f}）；"
                f"参考商品每套含 {package_count} 条。"
                if comp.category == "RAM"
                else f"本地数据库价格区间验证（{range_min:,.0f}-{range_max:,.0f}）"
            ),
        })

    return 已匹配核对结果, 未匹配配件


# ──────────────────────────────────────────────
# 检查器 1：价格验证
# ──────────────────────────────────────────────

class CurrencyChecker:
    """验证配件报价是否符合真实市场行情。"""

    DRIFT_THRESHOLD = 0.20   # 超过此偏差率触发警告
    FAIL_THRESHOLD  = 0.35   # 超过此偏差率标记为失败

    def run(
        self,
        build: BuildResult,
        currency_code: str = "CNY",
        currency_symbol: str = "¥",
        exchange_rate: float = 7.25,
        reference_candidates: Dict[str, List[Any]] | None = None,
    ) -> CurrencyCheckResult:

        timestamp = datetime.now(timezone.utc).isoformat()
        _, _, market_context = SUPPORTED_CURRENCIES.get(
            currency_code,
            (currency_symbol, exchange_rate, f"{currency_code} local retailers"),
        )

        # 先用本地数据库核对；无法匹配的配件再交给 LLM 估价
        数据库核对结果, 未匹配配件 = _数据库价格核对(build, reference_candidates or {})

        # 对未匹配的配件调用 LLM 进行实时估价
        LLM估价结果 = self._LLM估价(未匹配配件, currency_code, currency_symbol, market_context)

        # 合并两种来源的结果
        所有核对 = 数据库核对结果 + LLM估价结果
        return self._汇总结果(
            build,
            所有核对,
            timestamp,
            currency_code,
            currency_symbol,
            expected_check_count=len(build.components),
        )

    def _LLM估价(
        self,
        未匹配配件: List[Dict[str, Any]],
        currency_code: str,
        currency_symbol: str,
        market_context: str,
    ) -> List[Dict[str, Any]]:
        """对本地数据库未能匹配的配件，调用 LLM 进行市场价格估算。"""
        if not 未匹配配件:
            return []

        def 调用LLM() -> List[Dict[str, Any]]:
            llm = make_llm(temperature=0)
            prompt = ChatPromptTemplate.from_messages([
                (
                    "system",
                    f"You are a PC hardware pricing expert with up-to-date knowledge of "
                    f"{market_context}. All prices are in {currency_code} ({currency_symbol}). "
                    "Return only valid JSON.",
                ),
                (
                    "human",
                    """
为以下每个配件提供当前在 {market_context} 的零售估价（单位：{currency_code}）。

配件列表：
{components_json}

只返回 JSON 数组，顺序与输入一致：
[
  {{
    "category": "CPU",
    "name": "AMD Ryzen 5 7600",
    "quantity": 1,
    "unit_price": 1378,
    "stated_price": 1378,
    "estimated_price": 1350,
    "drift_pct": -2.6,
    "plausible": true,
    "note": "当前约 {currency_symbol}1350"
  }}
]

规则：
- drift_pct = ((stated - estimated) / estimated) × 100（正数表示报价偏高）
- stated_price 和 estimated_price 均为该行总价（单价 × 数量）
- plausible = true 当 abs(drift_pct) ≤ 20
- 如不确定，设 plausible 为 true 并在 note 中说明
""",
                ),
            ])

            chain = prompt | llm | StrOutputParser()
            raw = invoke_chain(chain, {
                "components_json": json.dumps(未匹配配件, indent=2),
                "currency_code":   currency_code,
                "currency_symbol": currency_symbol,
                "market_context":  market_context,
            }, "currency_check")

            # 去除可能的 Markdown 代码块标记
            text = re.sub(r"^```(?:json)?", "", raw.strip()).strip()
            text = re.sub(r"```$", "", text).strip()
            return json.loads(text)

        return run_with_fallback(调用LLM, lambda _: [], "CurrencyChecker")

    def _汇总结果(
        self,
        build: BuildResult,
        所有核对: List[Dict[str, Any]],
        timestamp: str,
        currency_code: str,
        currency_symbol: str,
        expected_check_count: int,
    ) -> CurrencyCheckResult:
        """根据核对结果计算总体偏差并生成警告。"""
        component_checks: List[Dict[str, Any]] = []
        warnings: List[str] = []
        verified_total = 0.0
        any_fail = False

        if 所有核对:
            for chk in 所有核对:
                estimated = chk.get("estimated_price", chk["stated_price"])
                drift = abs(chk.get("drift_pct", 0))
                verified_total += estimated
                component_checks.append(chk)

                if not chk.get("quantity_consistent", True):
                    any_fail = True
                    warnings.append(
                        f"{chk['category']} ({chk['name']}): 数量与包装规格不一致。"
                        "RAM 的 quantity 应为实际内存条数，price 应为单条价格。"
                    )
                elif drift > self.FAIL_THRESHOLD * 100:
                    any_fail = True
                    warnings.append(
                        f"{chk['category']} ({chk['name']}): "
                        f"报价 {currency_symbol}{chk['stated_price']:,.0f}，"
                        f"估价 {currency_symbol}{estimated:,.0f} — {drift:.0f}% 偏差（超出阈值）"
                    )
                elif drift > self.DRIFT_THRESHOLD * 100:
                    warnings.append(
                        f"{chk['category']} ({chk['name']}): "
                        f"报价 {currency_symbol}{chk['stated_price']:,.0f}，"
                        f"估价 {currency_symbol}{estimated:,.0f} — {drift:.0f}% 偏差（警告）"
                    )
        else:
            # 无法验证价格时，标记为失败并填充占位数据
            any_fail = True
            warnings.append("实时价格验证不可用，当前报价尚未得到独立核实。")
            for comp in build.components:
                component_checks.append({
                    "category":        comp.category,
                    "name":            f"{comp.brand} {comp.name}",
                    "quantity":        comp.quantity,
                    "unit_price":      round(comp.price, 2),
                    "stated_price":    comp.line_total,
                    "estimated_price": comp.line_total,
                    "drift_pct":       0.0,
                    "plausible":       False,
                    "note":            "价格验证暂不可用。",
                })
                verified_total += comp.line_total

        if len(component_checks) < expected_check_count:
            any_fail = True
            warnings.append(
                f"仅完成 {len(component_checks)}/{expected_check_count} 个配件的价格核验，"
                "未核验配件不能视为价格合理。"
            )

        verified_total = round(verified_total, 2)
        original_total = round(build.total_price, 2)
        overall_drift = (
            abs(original_total - verified_total) / verified_total * 100
            if verified_total > 0 else 0.0
        )

        if not 所有核对:
            notes = "实时价格验证不可用。"
        elif warnings:
            notes = f"总体价格偏差：{overall_drift:.1f}%。{len(warnings)} 个零件价格有异常。"
        else:
            notes = f"总体价格偏差：{overall_drift:.1f}%。价格合理。"

        return CurrencyCheckResult(
            passed=not any_fail,
            checked_at=timestamp,
            original_total=original_total,
            verified_total=verified_total,
            drift_pct=round(overall_drift, 2),
            component_checks=component_checks,
            warnings=warnings,
            notes=notes,
        )


# ──────────────────────────────────────────────
# 检查器 2：零件完整性与需求覆盖
# ──────────────────────────────────────────────

class PartsChecker:
    """验证配件是否完整，以及配置是否覆盖了用户的需求。"""

    def run(
        self,
        plan: PlanResult,
        build: BuildResult,
        user_input: str,
        evaluation: EvalResult | None = None,
    ) -> PartsCheckResult:

        missing_categories: List[str] = []
        compatibility_issues: List[str] = []
        budget_issues: List[str] = []
        requirement_gaps: List[str] = []

        # 检查类别完整性
        present = {comp.category for comp in build.components}
        missing_categories = [c for c in CATEGORIES if c not in present]

        # 检查预算超支情况
        if build.total_price > plan.budget * 1.10:
            budget_issues.append(
                f"总价 ${build.total_price:,.0f} 超出预算 ${plan.budget:,.0f} 10% 以上。"
            )
        elif build.total_price > plan.budget:
            budget_issues.append(
                f"总价 ${build.total_price:,.0f} 略超预算 ${plan.budget:,.0f}（10% 以内）。"
            )

        ram_compatibility, ram_value_gaps = _内存确定性问题(
            plan,
            build,
            user_input,
        )
        compatibility_issues.extend(ram_compatibility)
        requirement_gaps.extend(ram_value_gaps)

        # 如果已有评估结果，直接从中提取兼容性问题，避免重复调用 LLM
        if evaluation is not None:
            for key, item in evaluation.checklist.items():
                if isinstance(item, dict) and not item.get("pass", True):
                    compatibility_issues.append(item.get("note", key))
            requirement_gaps.extend([
                issue for issue in evaluation.issues
                if any(w in issue for w in ("要求", "约束", "目标", "缺少"))
            ])
            score = evaluation.score
            notes = evaluation.final_notes
        else:
            # 无评估结果时，调用 LLM 进行深度检查
            llm_结果 = self._LLM深度检查(plan, build, user_input)
            compatibility_issues.extend(llm_结果.get("compatibility_issues", []))
            requirement_gaps.extend(llm_结果.get("requirement_gaps", []))
            score = int(llm_结果.get("score", 7))
            notes = llm_结果.get("notes", "")

        if not notes:
            score = 7 if not (missing_categories or budget_issues) else 5
            notes = "LLM 深度检查不可用；仅执行了确定性检查。"

        passed = not (missing_categories or compatibility_issues or budget_issues or requirement_gaps)

        return PartsCheckResult(
            passed=passed,
            missing_categories=missing_categories,
            compatibility_issues=compatibility_issues,
            budget_issues=budget_issues,
            requirement_gaps=requirement_gaps,
            score=score,
            notes=notes,
        )

    def _LLM深度检查(
        self,
        plan: PlanResult,
        build: BuildResult,
        user_input: str,
    ) -> Dict[str, Any]:
        """调用 LLM 对配置进行需求覆盖和兼容性深度检查。"""
        def 调用LLM() -> Dict[str, Any]:
            llm = make_llm(temperature=0)
            prompt = ChatPromptTemplate.from_messages([
                ("system", "You are a strict PC build requirements auditor. Return only valid JSON."),
                (
                    "human",
                    """
对照用户原始需求审核此电脑配置。

用户需求：{user_input}

配置方案：
{plan_json}

最终配置：
{build_json}

只返回 JSON：
{{
  "compatibility_issues": ["例如：CPU 插槽不匹配"],
  "requirement_gaps": ["例如：用户要求 ITX 但配置使用了 ATX"],
  "score": 8,
  "notes": "一句话总结"
}}

检查项：用途匹配、分辨率/帧率、机箱尺寸、品牌偏好、插槽/DDR/电源兼容、RGB/静音/风道。
""",
                ),
            ])

            chain = prompt | llm | StrOutputParser()
            raw = invoke_chain(chain, {
                "user_input": user_input,
                "plan_json":  plan.model_dump_json(indent=2),
                "build_json": build.model_dump_json(indent=2),
            }, "parts_check")
            return extract_json(raw)

        return run_with_fallback(调用LLM, lambda _: {}, "PartsChecker")


# ──────────────────────────────────────────────
# 检查器 3：图像质量验证
# ──────────────────────────────────────────────

class ImageChecker:
    """验证生成的图像文件是否符合配置规格和视觉风格。"""

    MIN_SIZE_KB = 50
    MAX_SIZE_MB = 20

    def run(
        self,
        image_path: str,
        build: BuildResult,
        style: str,
        color_theme: str,
    ) -> ImageCheckResult:

        path = Path(image_path)
        issues: List[str] = []

        if not path.exists():
            return ImageCheckResult(
                passed=False, image_path=image_path,
                width=0, height=0, file_size_kb=0.0, format="unknown",
                content_match_score=0, issues=["图片文件不存在。"], notes="文件未找到。",
            )

        file_size_kb = path.stat().st_size / 1024
        fmt = path.suffix.lstrip(".").upper() or "PNG"

        # 文件大小检查
        if file_size_kb < self.MIN_SIZE_KB:
            issues.append(f"文件过小：{file_size_kb:.1f} KB，可能已损坏。")
        if file_size_kb > self.MAX_SIZE_MB * 1024:
            issues.append(f"文件过大：{file_size_kb/1024:.1f} MB。")

        # 图像尺寸检查（需要 Pillow）
        width, height = self._读取图像尺寸(path, fmt, issues)
        fmt = fmt  # 可能被 Pillow 更新

        # LLM 视觉内容匹配检查
        content_match_score, vision_notes, vision_issues = self._LLM视觉检查(
            path, build, style, color_theme
        )
        issues.extend(vision_issues)

        passed = len(issues) == 0 and content_match_score >= 5
        if not vision_notes:
            vision_notes = "图片看起来很好。" if passed else f"发现 {len(issues)} 个问题。"

        return ImageCheckResult(
            passed=passed,
            image_path=image_path,
            width=width,
            height=height,
            file_size_kb=round(file_size_kb, 1),
            format=fmt,
            content_match_score=content_match_score,
            issues=issues,
            notes=vision_notes,
        )

    def _读取图像尺寸(
        self,
        path: Path,
        fmt: str,
        issues: List[str],
    ) -> tuple[int, int]:
        """使用 Pillow 读取图像尺寸；Pillow 未安装时记录警告。"""
        try:
            from PIL import Image as PILImage
            with PILImage.open(path) as img:
                width, height = img.size
                if width < 256 or height < 256:
                    issues.append(f"图片分辨率过低：{width}×{height}。")
                return width, height
        except ImportError:
            issues.append("Pillow 未安装 — 无法验证图片尺寸。")
        except OSError as e:
            issues.append(f"无法打开图片：{e}")
        return 0, 0

    def _LLM视觉检查(
        self,
        path: Path,
        build: BuildResult,
        style: str,
        color_theme: str,
    ) -> tuple[int, str, List[str]]:
        """
        调用 GPT-4o-mini 视觉模型评估图像内容与配置规格的匹配程度。
        返回：(匹配分数, 说明文字, 问题列表)
        """
        def 调用视觉API() -> Dict[str, Any]:
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise RuntimeError("OPENAI_API_KEY 未设置。")

            from openai import OpenAI
            client = OpenAI(api_key=api_key)

            image_b64 = base64.b64encode(path.read_bytes()).decode("utf-8")
            ext = path.suffix.lstrip(".").lower() or "png"
            关键配件 = ", ".join(
                f"{c.brand} {c.name}" for c in build.components
                if c.category in ("CPU", "GPU", "Case", "Cooling")
            )

            started = perf_counter()
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                max_tokens=400,
                messages=[{
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/{ext};base64,{image_b64}",
                                "detail": "low",
                            },
                        },
                        {
                            "type": "text",
                            "text": f"""
评估此图像是否符合以下电脑配置规格：

期望风格：{style}
期望配色：{color_theme}
关键配件：{关键配件}

只返回 JSON：
{{
  "is_pc_build": true,
  "style_match": true,
  "color_match": true,
  "content_match_score": 8,
  "issues": [],
  "notes": "一句话总结"
}}

评分标准：10=完美，7-9=良好，4-6=基本符合但有偏差，1-3=勉强，0=空白或非PC图像。
""",
                        },
                    ],
                }],
            )
            record_external_usage(
                "image_check",
                getattr(response, "usage", None),
                perf_counter() - started,
                "gpt-4o-mini",
            )
            return extract_json(response.choices[0].message.content or "")

        parsed = run_with_fallback(调用视觉API, lambda _: {}, "ImageChecker")

        if not parsed:
            return 5, "视觉检查不可用。", []

        score = int(parsed.get("content_match_score", 5))
        notes = parsed.get("notes", "")
        issues: List[str] = list(parsed.get("issues", []))

        if not parsed.get("is_pc_build", True):
            issues.append("视觉模型：图片不像是电脑主机渲染图。")
        if not parsed.get("style_match", True):
            issues.append(f"视觉模型：风格与「{style}」不匹配。")
        if not parsed.get("color_match", True):
            issues.append(f"视觉模型：配色与「{color_theme}」不匹配。")

        return score, notes, issues


# ──────────────────────────────────────────────
# 顶层 Harness 入口
# ──────────────────────────────────────────────

def run_harness(
    plan: PlanResult,
    build: BuildResult,
    user_input: str,
    currency_code: str = "CNY",
    currency_symbol: str = "¥",
    exchange_rate: float = 7.25,
    image_path: str | None = None,
    image_style: str = "",
    image_color_theme: str = "",
    reference_candidates: Dict[str, List[Any]] | None = None,
    evaluation: EvalResult | None = None,
) -> HarnessResult:
    """依次运行三个检查器，返回综合验证结果。"""
    from .tools import check_compatibility, verify_prices

    currency = verify_prices(
        build,
        currency_code,
        currency_symbol,
        exchange_rate,
        reference_candidates,
    )
    compatibility = check_compatibility(plan, build, user_input)
    parts = PartsChecker().run(plan, build, user_input, evaluation=evaluation)
    for issue in compatibility["issues"]:
        if issue not in parts.compatibility_issues:
            parts.compatibility_issues.append(issue)
    if compatibility["issues"]:
        parts.passed = False
        parts.score = min(parts.score, 6)
    compatibility_notes = "; ".join(compatibility["warnings"])
    if compatibility_notes:
        parts.notes = (
            f"{parts.notes} {compatibility_notes}".strip()
            if parts.notes
            else compatibility_notes
        )
    image = (
        ImageChecker().run(image_path, build, image_style, image_color_theme)
        if image_path else None
    )

    checks_passed = [currency.passed, parts.passed]
    if image:
        checks_passed.append(image.passed)

    passed_count = sum(checks_passed)
    total_count  = len(checks_passed)

    summary = (
        f"验证完成：{passed_count}/{total_count} 项通过。 | "
        f"💰 货币：{'✅' if currency.passed else '⚠️'} (偏差 {currency.drift_pct:.1f}%) | "
        f"🔧 零件：{'✅' if parts.passed else '⚠️'} (评分 {parts.score}/10)"
    )
    if image:
        summary += f" | 🖼️ 图片：{'✅' if image.passed else '⚠️'} (匹配 {image.content_match_score}/10)"

    return HarnessResult(
        overall_passed=all(checks_passed),
        currency=currency,
        parts=parts,
        image=image,
        summary=summary,
    )
