"""
agent/ingestion/models.py
离线产品目录更新模块的数据模型。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SourceConfig:
    """单个爬取数据源的配置信息。"""
    source_id: str          # 数据源唯一标识
    url: str                # 目标页面地址
    category: str           # 硬件类别（CPU / GPU / ...）
    brand: str = ""         # 可选：人工指定品牌（优先于页面解析结果）
    model: str = ""         # 可选：人工指定型号
    product_id: str = ""    # 可选：人工指定产品 ID
    currency: str = "CNY"   # 页面价格的货币单位
    enabled: bool = True    # False 时跳过该数据源
    adapter: str = "jsonld" # 解析适配器：jsonld / lianli / raw
    source_role: str = "retail"  # official（官方规格页）或 retail（零售价格页）
    headers: dict[str, str] = field(default_factory=dict)  # 自定义请求头

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "SourceConfig":
        """从字典构造 SourceConfig，缺少必填字段时抛出 ValueError。"""
        必填字段 = ("source_id", "url", "category")
        缺失字段 = [k for k in 必填字段 if not str(value.get(k, "")).strip()]
        if 缺失字段:
            raise ValueError(f"数据源缺少必填字段：{', '.join(缺失字段)}")
        return cls(
            source_id=str(value["source_id"]).strip(),
            url=str(value["url"]).strip(),
            category=str(value["category"]).strip(),
            brand=str(value.get("brand", "")).strip(),
            model=str(value.get("model", "")).strip(),
            product_id=str(value.get("product_id", "")).strip(),
            currency=str(value.get("currency", "CNY")).upper().strip(),
            enabled=bool(value.get("enabled", True)),
            adapter=str(value.get("adapter", "jsonld")).lower().strip(),
            source_role=str(value.get("source_role", "retail")).lower().strip(),
            headers={str(k): str(v) for k, v in dict(value.get("headers", {})).items()},
        )


@dataclass(frozen=True)
class FetchResult:
    """单次 HTTP 请求的结果。"""
    url: str
    status_code: int
    body: str
    content_type: str
    etag: str = ""
    last_modified: str = ""
    not_modified: bool = False  # True 表示服务器返回 304，页面内容未变化


@dataclass(frozen=True)
class ProductObservation:
    """从页面解析出的单个产品的观测记录。"""
    source_id: str
    source_url: str
    category: str
    brand: str
    model: str
    product_id: str = ""
    price: float | None = None   # None 表示页面未包含价格信息
    currency: str = "CNY"
    availability: str = ""
    specs: str = ""
    socket: str = ""
    chipset: str = ""
    ram_type: str = ""
    form_factor: str = ""
    power_w: float = 0
    compatibility_tags: str = ""
    attributes: dict[str, str] = field(default_factory=dict)  # 页面提取的原始属性键值对
    raw_data: dict[str, Any] = field(default_factory=dict)     # 页面原始 JSON 数据，供调试用


@dataclass(frozen=True)
class MarketplaceCandidate:
    """电商平台上的一条商品候选记录。"""
    platform: str        # 平台名称，如 jd / taobao
    sku: str             # 平台商品 ID
    title: str           # 商品标题
    product_url: str     # 商品详情页地址
    category: str
    brand: str = ""
    seller: str = ""
    price: float | None = None
    currency: str = "CNY"
    availability: str = ""
    image_url: str = ""
    attributes: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "MarketplaceCandidate":
        """从字典构造候选商品，缺少必填字段时抛出 ValueError。"""
        必填字段 = ("platform", "sku", "title", "product_url", "category")
        缺失字段 = [k for k in 必填字段 if not str(value.get(k, "")).strip()]
        if 缺失字段:
            raise ValueError(f"候选商品缺少必填字段：{', '.join(缺失字段)}")
        raw_price = value.get("price")
        return cls(
            platform=str(value["platform"]).lower().strip(),
            sku=str(value["sku"]).strip(),
            title=str(value["title"]).strip(),
            product_url=str(value["product_url"]).strip(),
            category=str(value["category"]).strip(),
            brand=str(value.get("brand", "")).strip(),
            seller=str(value.get("seller", "")).strip(),
            price=float(raw_price) if raw_price not in (None, "") else None,
            currency=str(value.get("currency", "CNY")).upper().strip(),
            availability=str(value.get("availability", "")).strip(),
            image_url=str(value.get("image_url", "")).strip(),
            attributes={str(k): str(v) for k, v in dict(value.get("attributes", {})).items()},
        )


@dataclass(frozen=True)
class MatchDecision:
    """单次商品匹配的评分结果。"""
    official_product_id: str   # 官方产品 ID
    platform: str              # 候选商品所在平台
    sku: str                   # 候选商品 SKU
    score: int                 # 匹配分数 0-100
    status: str                # confirmed / review / rejected
    reasons: tuple[str, ...]   # 各项加分/扣分原因说明
