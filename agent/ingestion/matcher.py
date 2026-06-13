"""
agent/ingestion/matcher.py
确定性商品匹配模块，无需 LLM 调用。
将官方产品与电商平台上的候选商品进行匹配，输出匹配分数和状态。
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Iterable

from .models import MatchDecision, MarketplaceCandidate


# 自动确认阈值：分数 ≥ 90 直接标记为 confirmed
AUTO_CONFIRM_SCORE = 90
# 人工审核阈值：分数在 75-89 之间标记为 review
REVIEW_SCORE = 75

# 品牌别名映射（用于跨语言品牌名比对）
BRAND_ALIASES = {
    "lianli": {"lianli", "联力"},
}

# 配件/线材/替换件关键词（用于排除非主机商品）
ACCESSORY_WORDS = {
    "支架", "线材", "延长线", "控制器", "替换件", "转接", "螺丝", "防尘网",
    "显卡竖装", "bracket", "cable", "controller", "replacement", "adapter",
}

# 颜色标准名称及其别名
COLOR_WORDS = {
    "black":  {"black", "黑", "黑色"},
    "white":  {"white", "白", "白色"},
    "silver": {"silver", "银", "银色"},
}


@dataclass(frozen=True)
class OfficialProduct:
    """官方产品信息，作为匹配的基准。"""
    product_id: str
    brand: str
    model: str
    category: str
    specs: str = ""
    attributes: dict[str, str] | None = None


def 标准化名称(value: str) -> str:
    """将字符串标准化为可比较的形式：NFKC 规范化、转小写、只保留字母数字和中文。"""
    text = unicodedata.normalize("NFKC", value).casefold()
    text = text.replace("联力", "lianli")
    return "".join(c for c in text if c.isalnum())


def match_candidate(
    official: OfficialProduct,
    candidate: MarketplaceCandidate,
) -> MatchDecision:
    """
    对单个候选商品进行评分匹配。
    先检查硬性冲突（颜色/尺寸/版本不符则直接拒绝），再按型号/品牌/规格加分。
    """
    official_model = 标准化名称(official.model)
    candidate_title = 标准化名称(candidate.title)
    candidate_全文 = " ".join((candidate.title, candidate.brand, *candidate.attributes.values()))

    # 硬性冲突检查：不符则直接拒绝
    冲突原因 = _检查硬性冲突(official, candidate, candidate_全文)
    if 冲突原因:
        return MatchDecision(
            official.product_id, candidate.platform, candidate.sku,
            0, "rejected", (冲突原因,),
        )

    reasons: list[str] = []
    score = 0

    # 型号匹配（最高 60 分）
    if official_model and official_model in candidate_title:
        score += 60
        reasons.append("完整标准型号一致 +60")
    else:
        相似度 = SequenceMatcher(None, official_model, candidate_title).ratio()
        型号分 = round(相似度 * 45)
        score += 型号分
        reasons.append(f"型号相似度 {相似度:.0%} +{型号分}")

    # 品牌匹配（+20 分）
    if _品牌匹配(official.brand, candidate.brand, candidate.title):
        score += 20
        reasons.append("品牌一致 +20")
    else:
        reasons.append("品牌无法确认 +0")

    # 类别匹配（+10 分）
    if _类别匹配(official.category, candidate.category):
        score += 10
        reasons.append("分类一致 +10")
    else:
        reasons.append("分类不一致 +0")

    # 关键规格属性匹配（最高 +10 分）
    规格分 = _规格属性匹配分(official, candidate)
    if 规格分:
        score += 规格分
        reasons.append(f"关键规格一致 +{规格分}")

    score = min(score, 100)
    status = (
        "confirmed" if score >= AUTO_CONFIRM_SCORE
        else "review"  if score >= REVIEW_SCORE
        else "rejected"
    )

    return MatchDecision(
        official.product_id, candidate.platform, candidate.sku,
        score, status, tuple(reasons),
    )


def rank_candidates(
    official: OfficialProduct,
    candidates: Iterable[MarketplaceCandidate],
) -> list[MatchDecision]:
    """对所有候选商品评分并按分数倒序排列。"""
    decisions = [match_candidate(official, c) for c in candidates]
    return sorted(decisions, key=lambda d: (-d.score, d.sku))


# ──────────────────────────────────────────────
# 内部辅助函数
# ──────────────────────────────────────────────

def _检查硬性冲突(
    official: OfficialProduct,
    candidate: MarketplaceCandidate,
    candidate_全文: str,
) -> str:
    """检查官方产品与候选商品之间是否存在硬性冲突，有则返回冲突原因，无则返回空字符串。"""
    official_全文 = f"{official.model} {official.specs}"
    normalized_official = 标准化名称(official_全文)
    normalized_candidate = 标准化名称(candidate_全文)
    normalized_model = 标准化名称(official.model)

    # 候选是配件/线材/替换件（而官方产品不是）
    是配件 = any(标准化名称(w) in normalized_candidate for w in ACCESSORY_WORDS)
    官方是配件 = any(标准化名称(w) in normalized_official for w in ACCESSORY_WORDS)
    if 是配件 and not 官方是配件 and normalized_model not in normalized_candidate:
        return "候选是配件、线材或替换件"

    # 尺寸冲突（如散热器/风扇尺寸不同）
    official_尺寸 = _提取尺寸(official_全文)
    candidate_尺寸 = _提取尺寸(candidate_全文)
    if official_尺寸 and candidate_尺寸 and official_尺寸.isdisjoint(candidate_尺寸):
        return f"尺寸冲突：官网 {sorted(official_尺寸)}，候选 {sorted(candidate_尺寸)}"

    # 版本冲突（如 V2 vs V3）
    official_版本 = _提取版本(official_全文)
    candidate_版本 = _提取版本(candidate_全文)
    if official_版本 and candidate_版本 and official_版本 != candidate_版本:
        return f"版本冲突：官网 {official_版本}，候选 {candidate_版本}"

    # 包装数量冲突（如单只 vs 三联包）
    official_数量 = _提取包装数量(official_全文)
    candidate_数量 = _提取包装数量(candidate_全文)
    if official_数量 and candidate_数量 and official_数量 != candidate_数量:
        return f"包装数量冲突：官网 {official_数量}，候选 {candidate_数量}"

    # 颜色冲突
    official_颜色 = _提取颜色(official_全文)
    candidate_颜色 = _提取颜色(candidate_全文)
    if official_颜色 and candidate_颜色 and official_颜色 != candidate_颜色:
        return f"颜色冲突：官网 {official_颜色}，候选 {candidate_颜色}"

    return ""


def _品牌匹配(official_brand: str, candidate_brand: str, title: str) -> bool:
    official = 标准化名称(official_brand)
    candidate_全文 = 标准化名称(f"{candidate_brand} {title}")
    for canonical, aliases in BRAND_ALIASES.items():
        normalized_aliases = {标准化名称(a) for a in aliases}
        if official == canonical or official in normalized_aliases:
            return any(a in candidate_全文 for a in normalized_aliases)
    return bool(official and official in candidate_全文)


def _类别匹配(left: str, right: str) -> bool:
    """判断两个类别名是否指向同一类别（支持中英文别名）。"""
    类别别名组 = {
        "fans":    {"fan", "fans", "风扇", "机箱风扇"},
        "cooling": {"cooler", "cooling", "水冷", "散热器", "cpu散热"},
        "case":    {"case", "机箱"},
        "psu":     {"psu", "power supply", "电源"},
    }
    left_n  = 标准化名称(left)
    right_n = 标准化名称(right)
    if left_n == right_n:
        return True
    return any(
        left_n  in {标准化名称(i) for i in aliases}
        and right_n in {标准化名称(i) for i in aliases}
        for aliases in 类别别名组.values()
    )


def _规格属性匹配分(
    official: OfficialProduct,
    candidate: MarketplaceCandidate,
) -> int:
    """比较官方产品和候选商品的规格属性，返回 0-10 分。"""
    if not official.attributes or not candidate.attributes:
        return 0
    候选属性 = {标准化名称(k): 标准化名称(v) for k, v in candidate.attributes.items()}
    可比较数 = 0
    匹配数 = 0
    for key, value in official.attributes.items():
        normalized_key = 标准化名称(key)
        if normalized_key not in 候选属性:
            continue
        可比较数 += 1
        if 标准化名称(value) == 候选属性[normalized_key]:
            匹配数 += 1
    if not 可比较数:
        return 0
    return round(10 * 匹配数 / 可比较数)


def _提取尺寸(value: str) -> set[int]:
    """提取文本中的散热/风扇尺寸（如 120mm、240mm）。"""
    return {
        int(m)
        for m in re.findall(r"(?<!\d)(80|92|120|140|240|280|360|420)\s*mm", value, re.I)
    }


def _提取版本(value: str) -> str:
    """提取文本中的版本号（如 v2、v3）。"""
    match = re.search(r"\b(?:v|ver(?:sion)?)\s*([2-9])\b", value, re.I)
    return f"v{match.group(1)}" if match else ""


def _提取包装数量(value: str) -> int:
    """提取文本中的套装数量（如"三联包"→3，"3 pack"→3）。"""
    中文数字 = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
    patterns = [
        r"(?<!\d)([1-9])\s*(?:pack|pcs?)\b",
        r"(?<!\d)([1-9])\s*(?:只|个|枚|联包|联装)",
        r"([一二三四五六七八九])联(?:包|装)?",
        r"单只",
    ]
    for pattern in patterns:
        match = re.search(pattern, value, re.I)
        if not match:
            continue
        if pattern == r"单只":
            return 1
        raw = match.group(1)
        return int(raw) if raw.isdigit() else 中文数字[raw]
    return 0


def _提取颜色(value: str) -> str:
    """识别文本中的主要颜色（返回标准名称：black/white/silver）。"""
    normalized = 标准化名称(value)
    for canonical, aliases in COLOR_WORDS.items():
        if any(标准化名称(a) in normalized for a in aliases):
            return canonical
    return ""
