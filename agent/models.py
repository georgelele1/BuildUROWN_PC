"""
agent/models.py
整个流水线共用的 Pydantic 数据模型。
"""

from __future__ import annotations

from typing import Any, Dict, List

from pydantic import BaseModel, Field, computed_field, field_validator, model_validator


# 支持的硬件类别（顺序固定，供预算分配和校验使用）
CATEGORIES = [
    "CPU",
    "GPU",
    "Motherboard",
    "RAM",
    "Storage",
    "PSU",
    "Case",
    "Cooling",
    "Fans",
]


# ──────────────────────────────────────────────
# 配置相关模型
# ──────────────────────────────────────────────

class Component(BaseModel):
    """单个硬件配件。"""
    category: str
    brand: str
    name: str
    quantity: int = Field(default=1, ge=1)
    price: float           # 单件价格，单位为用户选择的货币
    specs: str
    reason: str            # 选择该配件的理由（中文）
    compatibility_notes: str = ""
    product_id: str = ""
    source_status: str = "unknown"
    evidence_url: str = ""

    @field_validator("price", mode="before")
    @classmethod
    def 保留两位小数(cls, v: Any) -> float:
        return round(float(v), 2)

    @computed_field
    @property
    def line_total(self) -> float:
        """该配件的行总价：单价 × 数量。"""
        return round(self.price * self.quantity, 2)


class BuildResult(BaseModel):
    """一套完整的电脑配置方案。"""
    build_name: str
    budget: float
    total_price: float
    target_use_case: str
    performance_summary: str
    components: List[Component]
    compatibility_summary: str
    upgrade_path: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def 自动修正总价(self) -> "BuildResult":
        """从配件列表重新计算总价，防止 LLM 输出错误数字。"""
        if self.components:
            self.total_price = round(sum(c.line_total for c in self.components), 2)
        return self


class EvalResult(BaseModel):
    """评估智能体对配置方案的审核结果。"""
    passed: bool
    score: int = Field(ge=0, le=10)
    issues: List[str] = Field(default_factory=list)
    fixes: List[str] = Field(default_factory=list)
    final_notes: str = ""
    checklist: Dict[str, Any] = Field(default_factory=dict)  # 评估清单详情


class PlanResult(BaseModel):
    """规划智能体从用户需求中提取的结构化方案。"""
    budget: float
    use_case: str
    target_resolution: str
    fps_target: str
    form_factor: str
    priorities: List[str]
    budget_allocation: Dict[str, float]   # 各类别预算占比，总和约为 1.0
    constraints: List[str]
    budget_tier: str = "mainstream"
    procurement_strategy: str = ""
    requirement_confidence: Dict[str, float] = Field(default_factory=dict)
    missing_requirements: List[str] = Field(default_factory=list)
    requires_clarification: bool = False
    category_price_ranges: Dict[str, Dict[str, float]] = Field(default_factory=dict)


# ──────────────────────────────────────────────
# 验证 Harness 相关模型
# ──────────────────────────────────────────────

class CurrencyCheckResult(BaseModel):
    """价格验证结果：将配件报价与真实市场价格对比。"""
    passed: bool
    checked_at: str                           # ISO 时间戳
    original_total: float
    verified_total: float
    drift_pct: float                          # 报价与估价的偏差百分比
    component_checks: List[Dict[str, Any]]    # 每个配件的详细对比结果
    warnings: List[str] = Field(default_factory=list)
    notes: str = ""


class PartsCheckResult(BaseModel):
    """零件完整性与兼容性检查结果。"""
    passed: bool
    missing_categories: List[str] = Field(default_factory=list)
    compatibility_issues: List[str] = Field(default_factory=list)
    budget_issues: List[str] = Field(default_factory=list)
    requirement_gaps: List[str] = Field(default_factory=list)
    score: int = Field(ge=0, le=10)
    notes: str = ""


class ImageCheckResult(BaseModel):
    """生成图像的质量与内容匹配检查结果。"""
    passed: bool
    image_path: str
    width: int
    height: int
    file_size_kb: float
    format: str
    content_match_score: int = Field(ge=0, le=10)  # LLM 视觉评分：图像与配置的匹配程度
    issues: List[str] = Field(default_factory=list)
    notes: str = ""


class HarnessResult(BaseModel):
    """整个验证流程的顶层汇总结果。"""
    overall_passed: bool
    currency: CurrencyCheckResult | None = None
    parts: PartsCheckResult | None = None
    image: ImageCheckResult | None = None
    summary: str = ""


# ──────────────────────────────────────────────
# 持久化记录模型
# ──────────────────────────────────────────────

class BuildRecord(BaseModel):
    """
    一次完整配置会话的持久化文档。
    存储在 SQLite，并可导出为自包含 JSON（图像以 base64 内嵌）。
    """
    record_id: str           # UUID
    created_at: str          # ISO-8601 时间戳
    user_input: str          # 用户原始输入（中文）
    currency_code: str = "CNY"
    currency_symbol: str = "¥"
    exchange_rate: float = 7.25

    plan: PlanResult
    build: BuildResult
    evaluation: EvalResult
    harness: HarnessResult

    image_prompt: str = ""
    image_style: str = ""
    image_color_theme: str = ""
    image_b64: str = ""          # PNG 的 base64 字符串；未生成图像时为空
    image_filename: str = ""

    # 相似度索引字段，用于快速数据库查询
    use_case_key: str = ""       # 标准化用途："gaming"、"editing" 等
    budget_usd: float = 0.0
    resolution_key: str = ""     # "1080p"、"1440p"、"4K"
    eval_score: int = 0
    usage_metrics: Dict[str, Any] = Field(default_factory=dict)
