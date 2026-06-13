"""
agent/chains.py
LLM 工厂函数、JSON 提取工具，以及 LLM 不可用时的静态备用配置。
智能体类不在此文件中定义，见 agent/agents/ 包。
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Callable, Dict, TypeVar

import httpx
from dotenv import load_dotenv
from openai import OpenAIError

load_dotenv()

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)
T = TypeVar("T")

# 尝试导入 LangChain；失败时所有智能体将使用备用逻辑
try:
    from langchain_openai import ChatOpenAI
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    _LANGCHAIN_AVAILABLE = True
except ImportError as e:
    logger.error("LangChain 导入失败：%s — 所有智能体将使用备用逻辑。", e)
    ChatOpenAI = None
    ChatPromptTemplate = None
    StrOutputParser = None
    _LANGCHAIN_AVAILABLE = False

from .models import (
    CATEGORIES,
    BuildResult,
    Component,
    PlanResult,
)

# 各货币对 USD 的近似汇率（仅用于备用逻辑估算）
_备用汇率 = {
    "USD": 1.0,
    "CNY": 7.25,
    "EUR": 0.92,
    "GBP": 0.79,
    "JPY": 149.0,
    "KRW": 1320.0,
    "TWD": 31.0,
    "AUD": 1.53,
}

# 各货币下 1500 USD 对应的默认预算值
_备用默认预算 = {
    货币: round(1500 * 汇率, 2)
    for 货币, 汇率 in _备用汇率.items()
}


# ──────────────────────────────────────────────
# LLM 工厂（按 temperature 缓存，避免重复创建 HTTP 客户端）
# ──────────────────────────────────────────────

_llm缓存: dict[float, Any] = {}


def make_llm(temperature: float = 0.2) -> Any:
    """创建或返回缓存的 ChatOpenAI 实例。"""
    if not _LANGCHAIN_AVAILABLE:
        raise RuntimeError("LangChain 未安装，请运行：pip install -r requirements.txt")

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY 未设置，请在 .env 文件中添加。")

    if temperature in _llm缓存:
        return _llm缓存[temperature]

    model = os.getenv("PC_BUILDER_MODEL", "gpt-4o-mini")
    llm = ChatOpenAI(
        model=model,
        api_key=api_key,
        temperature=temperature,
        timeout=90,
        max_retries=2,
    )
    _llm缓存[temperature] = llm
    return llm


# 可安全捕获并降级处理的错误类型
RECOVERABLE_AGENT_ERRORS = (
    RuntimeError,
    ValueError,
    TimeoutError,
    ConnectionError,
    OSError,
    httpx.HTTPError,
    OpenAIError,
)


def run_with_fallback(
    operation: Callable[[], T],
    fallback: Callable[[Exception], T],
    label: str,
) -> T:
    """
    执行 LLM 操作；若遇到可恢复的外部错误，则调用备用函数。
    编程错误（如 AttributeError）不会被捕获，以便开发时及时发现问题。
    """
    try:
        return operation()
    except RECOVERABLE_AGENT_ERRORS as exc:
        logger.warning("%s 失败，启用备用逻辑：%s", label, exc)
        return fallback(exc)


# ──────────────────────────────────────────────
# JSON 提取工具
# ──────────────────────────────────────────────

def extract_json(text: str) -> Dict[str, Any]:
    """去除 LLM 输出中的 Markdown 代码块标记，并解析 JSON。"""
    text = text.strip()
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # 尝试从文本中提取第一个 {...} 块
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            raise
        return json.loads(match.group(0))


# ──────────────────────────────────────────────
# 预算提取工具
# ──────────────────────────────────────────────

def extract_budget(user_input: str, default: float = 1500.0) -> float:
    """
    从用户输入中提取预算数值。
    会跳过分辨率（如 1080）和刷新率（如 144Hz）等容易误判的数字。
    """
    normalized = user_input.replace(",", "")

    # 优先匹配带有明确预算关键词的数字
    明确模式 = [
        r"(?:预算|預算|budget|最高|不超过|不超|控制在)\s*[:：]?\s*[¥$€£₩]?\s*(\d+(?:\.\d+)?)",
        r"[¥$€£₩]\s*(\d+(?:\.\d+)?)",
        r"(\d+(?:\.\d+)?)\s*(?:元|人民币|美元|美金|欧元|英镑|日元|韩元|新台币|澳元)",
    ]
    for 模式 in 明确模式:
        match = re.search(模式, normalized, re.I)
        if match:
            return float(match.group(1))

    # 兜底：取文本中最大的数字，但排除分辨率和刷新率
    候选值 = []
    for match in re.finditer(r"\b(\d{3,7}(?:\.\d+)?)\b", normalized):
        后缀 = normalized[match.end():match.end() + 3].lower()
        if 后缀.startswith(("p", "hz")):
            continue
        候选值.append(float(match.group(1)))

    return max(候选值) if 候选值 else default


# ──────────────────────────────────────────────
# 备用规划结果（LLM 不可用时使用）
# ──────────────────────────────────────────────

def fallback_plan(user_input: str, currency_code: str = "USD") -> PlanResult:
    """根据用户输入关键词，生成一个静态的规划结果。"""
    budget = extract_budget(
        user_input,
        default=_备用默认预算.get(currency_code, 1500.0),
    )
    lower = user_input.lower()

    if any(w in lower for w in ("游戏", "电竞", "game", "gaming")):
        use_case = "游戏"
    elif any(w in lower for w in ("剪辑", "视频", "edit", "editing")):
        use_case = "视频剪辑"
    elif any(w in lower for w in ("ai", "机器学习", "训练", "deep learning")):
        use_case = "AI/机器学习"
    elif any(w in lower for w in ("办公", "office")):
        use_case = "办公"
    else:
        use_case = "通用"

    if "1440" in lower:
        resolution = "1440p"
    elif "4k" in lower:
        resolution = "4K"
    else:
        resolution = "1080p"

    return PlanResult(
        budget=budget,
        use_case=use_case,
        target_resolution=resolution,
        fps_target="144Hz" if "144" in lower else "60Hz",
        form_factor="ATX",
        priorities=["GPU", "CPU", "RAM", "Storage", "PSU", "Case"],
        budget_allocation={
            "CPU": 0.18, "GPU": 0.38, "Motherboard": 0.10,
            "RAM": 0.08, "Storage": 0.08, "PSU": 0.07,
            "Case": 0.06, "Cooling": 0.03, "Fans": 0.02,
        },
        constraints=[
            "CPU 插槽与主板匹配",
            "内存 DDR 代数与主板匹配",
            "电源瓦数满足需求",
            "显卡和散热器适配机箱",
        ],
    )


# ──────────────────────────────────────────────
# 备用配置方案（LLM 不可用时使用）
# ──────────────────────────────────────────────

def fallback_build(plan: PlanResult, currency_code: str = "USD") -> BuildResult:
    """返回一套硬编码的高性价比配置，价格按汇率换算为目标货币。"""
    rate = _备用汇率.get(currency_code, 1.0)

    def 换算价格(usd: float) -> float:
        return round(usd * rate, 2)

    配件列表 = [
        Component(category="CPU",         brand="AMD",          name="Ryzen 5 7600",              price=换算价格(190), specs="6C/12T, AM5",           reason="兼顾游戏与生产力的高性价比处理器。",  compatibility_notes="使用 AM5 插槽。"),
        Component(category="GPU",         brand="NVIDIA",       name="GeForce RTX 4070 Super",    price=换算价格(540), specs="12GB VRAM",             reason="适合 1440p 高画质游戏。",           compatibility_notes="需要确认机箱显卡限长。"),
        Component(category="Motherboard", brand="MSI",          name="B650 Gaming Plus WiFi",     price=换算价格(170), specs="AM5, DDR5, ATX",        reason="提供兼容的 AM5 平台和无线网络。",    compatibility_notes="兼容 Ryzen 7000 与 DDR5 内存。"),
        Component(category="RAM",         brand="G.Skill",      name="Flare X5 32GB", quantity=2, price=换算价格(50), specs="2x16GB DDR5-6000",      reason="适合 AM5 平台的容量与频率组合。",    compatibility_notes="DDR5 内存与主板匹配；按两条 16GB 计数和计价。"),
        Component(category="Storage",     brand="WD",           name="Black SN770 2TB",           price=换算价格(120), specs="NVMe PCIe 4.0",         reason="提供较快的应用和游戏加载速度。",    compatibility_notes="需要主板 M.2 插槽。"),
        Component(category="PSU",         brand="Corsair",      name="RM750e",                    price=换算价格(100), specs="750W 80+ Gold",         reason="功率充足并保留升级余量。",          compatibility_notes="可覆盖当前 CPU 与 GPU 功耗。"),
        Component(category="Case",        brand="NZXT",         name="H5 Flow",                   price=换算价格(95),  specs="ATX airflow case",      reason="兼顾风道和外观。",                 compatibility_notes="支持 ATX 主板。"),
        Component(category="Cooling",     brand="Thermalright", name="Peerless Assassin 120 SE",  price=换算价格(35),  specs="Dual tower air cooler", reason="高性价比双塔风冷。",               compatibility_notes="需要确认内存和机箱高度余量。"),
        Component(category="Fans",        brand="Arctic",       name="P12 PWM", quantity=3,        price=换算价格(9),   specs="120mm PWM fan",         reason="改善机箱风道。",                   compatibility_notes="建议配置为前进风、后上出风。"),
    ]

    total = round(sum(c.line_total for c in 配件列表), 2)

    return BuildResult(
        build_name=f"{plan.use_case} 性价比配置",
        budget=plan.budget,
        total_price=total,
        target_use_case=plan.use_case,
        performance_summary=f"面向 {plan.target_resolution} {plan.fps_target}，兼顾 CPU 与 GPU 性能。",
        components=配件列表,
        compatibility_summary="AM5 处理器、AM5 主板、DDR5 内存、ATX 机箱和 750W 电源相互兼容。",
        upgrade_path=[
            "升级显卡以获得更强的 4K 游戏性能。",
            "增加 NVMe 存储容量。",
            "升级 Ryzen 7 以改善重度生产力性能。",
        ],
    )
