"""
agent/ingestion/adapters.py
页面解析适配器：将公开的结构化数据转换为 ProductObservation。

支持两种适配器：
  jsonld  — 从 JSON-LD <script> 标签中提取 Product 结构化数据（通用）
  lianli  — 联力官方网站的两步解析（先抓 Shell 页，再抓 Body.js）
"""

from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urljoin

from .models import ProductObservation, SourceConfig


# ──────────────────────────────────────────────
# HTML 解析器（内部使用）
# ──────────────────────────────────────────────

class _结构化数据解析器(HTMLParser):
    """从 HTML 中提取 JSON-LD 脚本块和 og:/product: meta 标签。"""

    def __init__(self) -> None:
        super().__init__()
        self.json_ld: list[str] = []      # 所有 JSON-LD 脚本块的原始文本
        self.meta: dict[str, str] = {}    # meta 标签 name/property → content
        self._in_json_ld = False
        self._buffer: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        属性 = {k.lower(): v or "" for k, v in attrs}
        if tag.lower() == "script" and 属性.get("type", "").lower() == "application/ld+json":
            self._in_json_ld = True
            self._buffer = []
        elif tag.lower() == "meta":
            key = 属性.get("property") or 属性.get("name")
            content = 属性.get("content", "")
            if key and content:
                self.meta[key.lower()] = content.strip()

    def handle_data(self, data: str) -> None:
        if self._in_json_ld:
            self._buffer.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "script" and self._in_json_ld:
            self.json_ld.append("".join(self._buffer).strip())
            self._in_json_ld = False
            self._buffer = []


class _联力ShellParser(HTMLParser):
    """从联力产品页 Shell HTML 中提取 Body.js 脚本的 URL。"""

    def __init__(self) -> None:
        super().__init__()
        self.body_script_url = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "script":
            return
        属性 = {k.lower(): v or "" for k, v in attrs}
        src = 属性.get("src", "")
        if "body.js" in src.lower():
            self.body_script_url = src


class _联力内容Parser(HTMLParser):
    """从联力 Body.js 渲染的 HTML 中提取产品型号和规格文本。"""

    def __init__(self) -> None:
        super().__init__()
        self.model = ""
        self.text: list[str] = []
        self._in_heading = False
        self._ignored_depth = 0   # script/style 嵌套深度，>0 时忽略文本

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in ("script", "style"):
            self._ignored_depth += 1
        if tag.lower() == "h1":
            self._in_heading = True

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in ("script", "style") and self._ignored_depth:
            self._ignored_depth -= 1
        if tag.lower() == "h1":
            self._in_heading = False

    def handle_data(self, data: str) -> None:
        if self._ignored_depth:
            return
        value = " ".join(data.split())
        if not value:
            return
        if self._in_heading and not self.model:
            self.model = value
        self.text.append(value)


# ──────────────────────────────────────────────
# 公开解析函数
# ──────────────────────────────────────────────

def parse_product_page(source: SourceConfig, html: str) -> ProductObservation:
    """
    从通用 HTML 页面中提取产品信息。
    优先使用 JSON-LD 结构化数据；无结构化数据且 adapter=jsonld 时抛出异常。
    """
    parser = _结构化数据解析器()
    parser.feed(html)
    product = _查找Product节点(parser.json_ld)

    if not product and source.adapter == "jsonld":
        raise ValueError("页面不包含 Product JSON-LD 结构化数据")

    product = product or {}
    brand = source.brand or _取品牌名(product.get("brand"))
    model = (
        source.model
        or _取文本(product.get("model"))
        or _取文本(product.get("name"))
        or parser.meta.get("og:title", "")
    )
    if not brand or not model:
        raise ValueError("无法从页面确定品牌和型号")

    offer = _取第一个报价(product.get("offers"))
    price = _取正数(
        offer.get("price")
        or offer.get("lowPrice")
        or parser.meta.get("product:price:amount")
    )
    currency = (
        _取文本(offer.get("priceCurrency"))
        or parser.meta.get("product:price:currency", "")
        or source.currency
    ).upper()

    属性字典 = _取附加属性(product.get("additionalProperty"))
    描述 = _取文本(product.get("description"))
    specs = _拼接规格(描述, 属性字典)

    return ProductObservation(
        source_id=source.source_id,
        source_url=source.url,
        category=source.category,
        brand=brand,
        model=model,
        product_id=source.product_id or _取文本(product.get("sku")),
        price=price,
        currency=currency,
        availability=_取文本(offer.get("availability")).rsplit("/", 1)[-1],
        specs=specs,
        socket=_取属性(属性字典, "socket", "cpu socket"),
        chipset=_取属性(属性字典, "chipset"),
        ram_type=_取属性(属性字典, "memory type", "ram type", "ddr"),
        form_factor=_取属性(属性字典, "form factor"),
        power_w=_提取功耗(属性字典, specs),
        compatibility_tags="|".join(
            v for v in (
                _取属性(属性字典, "socket", "cpu socket"),
                _取属性(属性字典, "memory type", "ram type", "ddr"),
                _取属性(属性字典, "form factor"),
            ) if v
        ),
        attributes=属性字典,
        raw_data=product,
    )


def 联力Body脚本URL(page_url: str, html: str) -> str:
    """从联力产品页 Shell HTML 中提取 Body.js 的完整 URL。"""
    parser = _联力ShellParser()
    parser.feed(html)
    if not parser.body_script_url:
        raise ValueError("联力产品页未找到 Body.js 脚本")
    return urljoin(page_url, parser.body_script_url)


def parse_lianli_body(source: SourceConfig, body_javascript: str) -> ProductObservation:
    """从联力 Body.js 中解析产品型号和规格文本。"""
    match = re.search(
        r"document\.write\(\s*'(?P<body>.*?)'\s*\)\s*;?\s*$",
        body_javascript,
        re.DOTALL,
    )
    if not match:
        raise ValueError("不支持的联力 Body.js 格式")

    html = _解码JS字符串(match.group("body"))
    parser = _联力内容Parser()
    parser.feed(html)

    model = source.model or parser.model
    if not model:
        raise ValueError("无法从联力 Body.js 确定产品型号")

    # 去重并过滤无意义文本
    seen: set[str] = set()
    有用文本: list[str] = []
    for line in parser.text:
        if line in seen or line == model or len(line) < 2:
            continue
        seen.add(line)
        有用文本.append(line)
    specs = "; ".join(有用文本)[:8000]

    # 从 URL 提取产品 ID（如 /productinfo/12345.html → lianli-12345）
    product_id = source.product_id
    if not product_id:
        url_match = re.search(r"/productinfo/(\d+)\.html", source.url)
        product_id = f"lianli-{url_match.group(1)}" if url_match else ""

    return ProductObservation(
        source_id=source.source_id,
        source_url=source.url,
        category=source.category,
        brand=source.brand or "LIAN LI",
        model=model,
        product_id=product_id,
        specs=specs,
        compatibility_tags="official-spec",
        raw_data={"adapter": "lianli"},
    )


# ──────────────────────────────────────────────
# 内部辅助函数
# ──────────────────────────────────────────────

def _解码JS字符串(value: str) -> str:
    """将 JavaScript 字符串中的转义序列（\\uXXXX、\\n 等）转换为对应字符。"""
    def 替换Unicode(match: re.Match[str]) -> str:
        return chr(int(match.group(1), 16))

    result = re.sub(r"\\u([0-9a-fA-F]{4})", 替换Unicode, value)
    转义替换表 = [
        (r"\r", "\r"), (r"\n", "\n"), (r"\t", "\t"),
        (r"\/", "/"), (r"\'", "'"), (r'\"', '"'), (r"\\", "\\"),
    ]
    for escaped, plain in 转义替换表:
        result = result.replace(escaped, plain)
    return result


def _查找Product节点(blocks: list[str]) -> dict[str, Any]:
    """在所有 JSON-LD 脚本块中递归查找 @type=Product 的节点。"""
    for block in blocks:
        if not block:
            continue
        try:
            data = json.loads(block)
        except json.JSONDecodeError:
            continue
        for node in _遍历JSON(data):
            node_type = node.get("@type", "")
            types = node_type if isinstance(node_type, list) else [node_type]
            if any(str(t).lower() == "product" for t in types):
                return node
    return {}


def _遍历JSON(value: Any):
    """递归遍历 JSON 树，逐一产出所有 dict 节点。"""
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _遍历JSON(child)
    elif isinstance(value, list):
        for item in value:
            yield from _遍历JSON(item)


def _取第一个报价(value: Any) -> dict[str, Any]:
    """从 offers 字段中取第一个报价对象。"""
    if isinstance(value, dict):
        if isinstance(value.get("offers"), list):
            return _取第一个报价(value["offers"])
        return value
    if isinstance(value, list):
        return next((item for item in value if isinstance(item, dict)), {})
    return {}


def _取品牌名(value: Any) -> str:
    if isinstance(value, dict):
        return _取文本(value.get("name"))
    return _取文本(value)


def _取附加属性(value: Any) -> dict[str, str]:
    """将 additionalProperty 数组转换为 {属性名: 属性值} 字典。"""
    items = value if isinstance(value, list) else [value]
    属性: dict[str, str] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        name = _取文本(item.get("name") or item.get("propertyID")).lower()
        val = _取文本(item.get("value"))
        if name and val:
            属性[name] = val
    return 属性


def _取属性(属性字典: dict[str, str], *候选名: str) -> str:
    """在属性字典中按候选名依次查找（支持模糊匹配，名称包含即可），返回第一个匹配的值。"""
    for name in 候选名:
        target = name.lower()
        for key, value in 属性字典.items():
            if target == key or target in key:
                return value
    return ""


def _拼接规格(描述: str, 属性字典: dict[str, str]) -> str:
    """将产品描述和属性字典拼接为规格字符串。"""
    parts = [描述] if 描述 else []
    parts.extend(f"{k}: {v}" for k, v in 属性字典.items())
    return "; ".join(parts)


def _提取功耗(属性字典: dict[str, str], specs: str) -> float:
    """从属性字典或规格文本中提取功耗瓦数。"""
    首选值 = _取属性(属性字典, "tdp", "power", "wattage", "recommended power supply")
    match = re.search(r"(\d+(?:\.\d+)?)\s*w", 首选值 or specs, re.I)
    return float(match.group(1)) if match else 0


def _取正数(value: Any) -> float | None:
    """将任意值解析为正浮点数；无法解析或为负数时返回 None。"""
    if value is None:
        return None
    cleaned = re.sub(r"[^\d.]", "", str(value).replace(",", ""))
    if not cleaned:
        return None
    number = float(cleaned)
    return number if number > 0 else None


def _取文本(value: Any) -> str:
    """安全地将任意值转为去首尾空格的字符串；None 时返回空字符串。"""
    return str(value).strip() if value is not None else ""


# Backward-compatible English public name.
lianli_body_script_url = 联力Body脚本URL
