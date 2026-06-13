"""
agent/product_catalog.py
基于 SQLite 的本地产品目录，从 CSV 数据集导入。
为每个硬件类别提供预算范围内的候选产品，供配置智能体参考。
"""

from __future__ import annotations

import csv
import json
import re
import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from .budget_policy import BuildPolicy
from .models import CATEGORIES, PlanResult


# CSV 列名到标准类别名的映射（支持中英文）
_类别映射 = {
    "CPU": "CPU",       "处理器": "CPU",
    "GPU": "GPU",       "显卡": "GPU",
    "Motherboard": "Motherboard", "主板": "Motherboard",
    "RAM": "RAM",       "内存": "RAM",
    "SSD": "Storage",   "Storage": "Storage", "固态硬盘": "Storage",
    "PSU": "PSU",       "电源": "PSU",
    "Case": "Case",     "机箱": "Case",
    "Cooler": "Cooling","Cooling": "Cooling", "散热器": "Cooling",
    "Fan": "Fans",      "Fans": "Fans",       "机箱风扇": "Fans",
}


@dataclass(frozen=True)
class ProductCandidate:
    """数据库中一条产品候选记录。"""
    product_id: str
    category: str
    brand: str
    model: str
    price: float          # 参考价（目标货币）
    price_min: float
    price_max: float
    currency_code: str
    specs: str
    socket: str
    chipset: str
    ram_type: str
    form_factor: str
    power_w: float
    compatibility_tags: str
    source: str
    source_url: str
    last_checked_date: str

    def model_dump(self) -> dict:
        return asdict(self)


class ProductCatalog:
    """本地产品目录：初始化时自动从 CSV 导入数据，并提供按规划查询候选产品的接口。"""

    def __init__(self, db_path: Path, csv_paths: Iterable[Path] = ()) -> None:
        self.db_path = Path(db_path)
        self.csv_paths = [Path(p) for p in csv_paths]
        self._初始化数据库()

    def _连接(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _初始化数据库(self) -> None:
        """建表、补全缺失列、建索引；若表为空则从 CSV 导入初始数据。"""
        with closing(self._连接()) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS products (
                    product_id        TEXT PRIMARY KEY,
                    category          TEXT NOT NULL,
                    brand             TEXT NOT NULL,
                    model             TEXT NOT NULL,
                    price_min_cny     REAL NOT NULL,
                    price_max_cny     REAL NOT NULL,
                    specs             TEXT NOT NULL DEFAULT '',
                    socket            TEXT NOT NULL DEFAULT '',
                    chipset           TEXT NOT NULL DEFAULT '',
                    ram_type          TEXT NOT NULL DEFAULT '',
                    form_factor       TEXT NOT NULL DEFAULT '',
                    power_w           REAL NOT NULL DEFAULT 0,
                    compatibility_tags TEXT NOT NULL DEFAULT '',
                    source            TEXT NOT NULL DEFAULT '',
                    source_url        TEXT NOT NULL DEFAULT '',
                    last_checked_date TEXT NOT NULL DEFAULT '',
                    data_status       TEXT NOT NULL DEFAULT 'active',
                    updated_at        TEXT NOT NULL DEFAULT '',
                    UNIQUE(category, brand, model)
                )
            """)

            # 兼容旧版数据库：补全后来新增的列
            现有列 = {row["name"] for row in conn.execute("PRAGMA table_info(products)").fetchall()}
            if "data_status" not in 现有列:
                conn.execute("ALTER TABLE products ADD COLUMN data_status TEXT NOT NULL DEFAULT 'active'")
            if "updated_at" not in 现有列:
                conn.execute("ALTER TABLE products ADD COLUMN updated_at TEXT NOT NULL DEFAULT ''")

            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_products_category_price "
                "ON products(category, price_min_cny, price_max_cny)"
            )

            # 仅在表为空时导入 CSV
            if conn.execute("SELECT COUNT(*) FROM products").fetchone()[0] == 0:
                for csv_path in self.csv_paths:
                    if csv_path.exists():
                        self._导入CSV(conn, csv_path)

            conn.commit()

    def _导入CSV(self, conn: sqlite3.Connection, path: Path) -> None:
        """从单个 CSV 文件导入产品数据（已存在则跳过）。"""
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader, 1):
                product = _解析CSV行(row, path.stem, idx)
                if product is None:
                    continue
                conn.execute(
                    """
                    INSERT OR IGNORE INTO products (
                        product_id, category, brand, model,
                        price_min_cny, price_max_cny, specs, socket, chipset,
                        ram_type, form_factor, power_w, compatibility_tags,
                        source, source_url, last_checked_date
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    product,
                )

    def count(self) -> int:
        """返回数据库中的产品总数。"""
        with closing(self._连接()) as conn:
            return int(conn.execute("SELECT COUNT(*) FROM products").fetchone()[0])

    def search_for_plan(
        self,
        plan: PlanResult,
        currency_code: str,
        exchange_rate: float,
        per_category: int = 3,
        policy: BuildPolicy | None = None,
    ) -> dict[str, list[ProductCandidate]]:
        """
        为规划中的每个硬件类别查询符合预算的候选产品。
        自动根据已选 CPU 的插槽类型过滤主板，根据主板内存类型过滤内存。
        """
        target_rate = exchange_rate if exchange_rate > 0 else 1.0
        # 将用户预算换算为人民币（数据库存储单位为人民币）
        budget_cny = plan.budget / target_rate * 7.25
        candidates: dict[str, list[ProductCandidate]] = {}

        with closing(self._连接()) as conn:
            for category in CATEGORIES:
                rows = self._查询类别候选(
                    conn, category, plan, budget_cny,
                    policy, per_category, candidates,
                )
                # 过滤封闭机箱需求
                if category == "Case" and _需要封闭机箱(plan):
                    rows = [r for r in rows if _是封闭机箱(r)]
                # 最终过滤：参考价不超过价格上限
                price_range = _price_range_cny(plan, category, budget_cny, policy)
                rows = _select_price_band_rows(
                    rows,
                    price_range,
                    per_category,
                )

                candidates[category] = [
                    _行转候选产品(row, currency_code, target_rate)
                    for row in rows
                ]

        return candidates

    def _查询类别候选(
        self,
        conn: sqlite3.Connection,
        category: str,
        plan: PlanResult,
        budget_cny: float,
        policy: BuildPolicy | None,
        per_category: int,
        已选候选: dict[str, list[ProductCandidate]],
    ) -> list[sqlite3.Row]:
        """构建并执行单个类别的查询，返回原始数据库行。"""
        price_range = _price_range_cny(plan, category, budget_cny, policy)
        ceiling_cny = price_range["stretch"]
        target_cny = price_range["target"]

        # 构建兼容性过滤条件
        compat_sql, compat_params = _兼容性过滤SQL(category, plan, 已选候选)

        # 确定排序方式
        order_sql, order_params = _排序SQL(category, policy, target_cny)

        # 电源和机箱多查一些，用于后续过滤
        query_limit = 40

        rows = conn.execute(
            f"""
            SELECT * FROM products
            WHERE category = ? AND price_min_cny <= ?
            {compat_sql}
            ORDER BY {order_sql}
            LIMIT ?
            """,
            (category, ceiling_cny, *compat_params, *order_params, query_limit),
        ).fetchall()

        # 核显办公场景：优先选择带集成显卡的 CPU
        if category == "CPU" and rows and rows[0]["socket"] and policy and policy.profile == "office_igpu":
            rows = self._过滤核显CPU(conn, category, ceiling_cny, rows, target_cny, per_category)

        return rows

    def _过滤核显CPU(
        self,
        conn: sqlite3.Connection,
        category: str,
        ceiling_cny: float,
        original_rows: list[sqlite3.Row],
        target_cny: float,
        per_category: int,
    ) -> list[sqlite3.Row]:
        """针对核显办公场景，重新查询并优先返回带集成显卡的 CPU。"""
        primary_socket = original_rows[0]["socket"].split("|")[0].strip()
        rows = conn.execute(
            """
            SELECT * FROM products
            WHERE category = ?
              AND price_min_cny <= ?
              AND socket LIKE ?
              AND (model GLOB ? OR specs LIKE ? OR specs LIKE ?)
            ORDER BY
              CASE WHEN model LIKE '%G%' THEN 0 ELSE 1 END ASC,
              ABS(((price_min_cny + price_max_cny) / 2.0) - ?) ASC,
              last_checked_date DESC
            LIMIT ?
            """,
            (category, ceiling_cny, f"%{primary_socket}%", "*G", "%强核显%", "%Vega%", target_cny, per_category),
        ).fetchall()
        return rows if rows else original_rows


# ──────────────────────────────────────────────
# 模块级辅助函数
# ──────────────────────────────────────────────

def _price_range_cny(
    plan: PlanResult,
    category: str,
    budget_cny: float,
    policy: BuildPolicy | None,
) -> dict[str, float]:
    conversion = budget_cny / plan.budget if plan.budget > 0 else 1.0
    configured = plan.category_price_ranges.get(category, {})
    if configured:
        price_range = {
            key: max(float(configured.get(key, 0)) * conversion, 0)
            for key in ("min", "target", "max", "stretch")
        }
        if category not in ("CPU", "GPU"):
            price_range["stretch"] = price_range["max"]
        return price_range

    allocation = plan.budget_allocation.get(category, 0.08)
    maximum_share = (
        policy.maximum_shares.get(category, allocation * 1.25)
        if policy
        else allocation * 1.25
    )
    target = budget_cny * allocation
    maximum = budget_cny * maximum_share
    price_range = {
        "min": target * 0.72,
        "target": target,
        "max": maximum,
        "stretch": maximum * 1.10,
    }
    if category not in ("CPU", "GPU"):
        price_range["stretch"] = maximum
    return price_range


def _select_price_band_rows(
    rows: list[sqlite3.Row],
    price_range: dict[str, float],
    limit: int,
) -> list[sqlite3.Row]:
    """Return target, cheaper fallback, and stretch choices without duplicates."""
    if limit <= 0:
        return []

    target = price_range["target"]
    minimum = price_range["min"]
    maximum = price_range["max"]
    stretch = price_range["stretch"]

    target_rows = sorted(
        (row for row in rows if minimum <= _参考价格CNY(row) <= maximum),
        key=lambda row: abs(_参考价格CNY(row) - target),
    )
    cheaper_rows = sorted(
        (row for row in rows if _参考价格CNY(row) < minimum),
        key=_参考价格CNY,
        reverse=True,
    )
    stretch_rows = sorted(
        (row for row in rows if maximum < _参考价格CNY(row) <= stretch),
        key=_参考价格CNY,
    )

    selected: list[sqlite3.Row] = []
    seen: set[str] = set()

    def add(row: sqlite3.Row) -> None:
        product_id = str(row["product_id"])
        if product_id not in seen and len(selected) < limit:
            selected.append(row)
            seen.add(product_id)

    for row in target_rows[:2]:
        add(row)
    if cheaper_rows:
        add(cheaper_rows[0])
    if stretch_rows:
        add(stretch_rows[0])
    for row in (*target_rows[2:], *cheaper_rows[1:], *stretch_rows[1:]):
        add(row)
        if len(selected) >= limit:
            break
    return selected


def _兼容性过滤SQL(
    category: str,
    plan: PlanResult,
    已选候选: dict[str, list[ProductCandidate]],
) -> tuple[str, list[str]]:
    """根据类别和已选配件，生成兼容性过滤的 SQL 片段和参数。"""
    if category == "Motherboard":
        # 按已选 CPU 的插槽类型过滤主板
        sockets = _提取候选字段值(已选候选.get("CPU", []), "socket")
        return _LIKE过滤SQL("socket", sockets)

    if category == "RAM":
        # 按已选主板的内存类型过滤内存
        ram_types = _提取候选字段值(已选候选.get("Motherboard", []), "ram_type")
        return _LIKE过滤SQL("ram_type", ram_types)

    if category == "Case" and _需要全塔(plan):
        # 用户要求全塔机箱
        return (
            "AND (specs LIKE ? OR form_factor LIKE ? OR compatibility_tags LIKE ?)",
            ["%全塔%", "%全塔%", "%全塔%"],
        )

    return "", []


def _排序SQL(
    category: str,
    policy: BuildPolicy | None,
    target_cny: float,
) -> tuple[str, list]:
    """根据类别和策略，生成 ORDER BY 子句和对应参数。"""
    if policy and policy.selection_modes.get(category) == "minimum_adequate":
        # 经济类别：按最低价排序
        return "price_min_cny ASC, price_max_cny ASC", []

    if policy and policy.profile == "office_igpu" and category == "RAM":
        # 核显办公的内存：排除 RGB，按最低价排序
        return "CASE WHEN model LIKE '%RGB%' OR specs LIKE '%RGB%' THEN 1 ELSE 0 END ASC, price_min_cny ASC, price_max_cny ASC", []

    # 默认：按距离目标价最近排序
    return "ABS(((price_min_cny + price_max_cny) / 2.0) - ?) ASC, last_checked_date DESC", [target_cny]


def _提取候选字段值(candidates: list[ProductCandidate], field: str) -> set[str]:
    """从候选产品列表中提取指定字段的所有非空值（支持 | 分隔的多值）。"""
    values: set[str] = set()
    for c in candidates:
        raw = str(getattr(c, field, ""))
        values.update(v.strip() for v in raw.split("|") if v.strip())
    return values


def _LIKE过滤SQL(column: str, values: set[str]) -> tuple[str, list[str]]:
    """生成针对多个值的 LIKE OR 过滤 SQL 和参数。"""
    if not values:
        return "", []
    clauses = " OR ".join(f"{column} LIKE ?" for _ in values)
    return f"AND ({clauses})", [f"%{v}%" for v in sorted(values)]


def _需要全塔(plan: PlanResult) -> bool:
    text = " ".join([plan.form_factor, *plan.constraints]).lower()
    return "全塔" in text or "full tower" in text


def _需要封闭机箱(plan: PlanResult) -> bool:
    text = " ".join(plan.constraints).lower()
    return any(w in text for w in ("不要玻璃", "无玻璃", "封闭式侧板", "钢侧板", "no glass"))


def _是封闭机箱(row: sqlite3.Row) -> bool:
    """判断机箱是否为封闭（非玻璃侧透）款式。"""
    text = " ".join(
        str(row[f]) for f in ("model", "specs", "form_factor", "compatibility_tags")
    ).lower()
    有封闭标识 = any(w in text for w in ("钢侧板", "无侧透", "无玻璃", "closed"))
    有玻璃标识 = any(w in text for w in ("玻璃", "海景房", "panoramic", "glass"))
    return 有封闭标识 and not 有玻璃标识


def _参考价格CNY(row: sqlite3.Row) -> float:
    """计算产品的参考价格（种子数据取70%分位，爬虫数据取50%分位）。"""
    is_seed = "seed" in str(row["source"]).lower() or "种子" in str(row["source"]).lower()
    ratio = 0.70 if is_seed else 0.50
    return row["price_min_cny"] + (row["price_max_cny"] - row["price_min_cny"]) * ratio


def _解析CSV行(row: dict[str, str], source_name: str, index: int) -> tuple | None:
    """
    解析 CSV 的单行数据，返回供 INSERT 使用的元组。
    自动识别中英文列名；类别不在映射表中则返回 None（跳过）。
    """
    is_english = "part_id" in row

    def 取值(en_key: str, cn_key: str) -> str:
        return row.get(en_key, "") if is_english else row.get(cn_key, "")

    raw_category = 取值("category", "类别")
    category = _类别映射.get(raw_category)
    if category is None:
        return None

    brand = 取值("brand", "品牌")
    model = 取值("model", "型号")
    if not brand or not model:
        return None

    product_id = row.get("part_id") or f"{source_name}-{index:04d}"
    price_min = _安全转浮点(取值("estimated_price_min_cny", "参考最低价_人民币"))
    price_max = _安全转浮点(取值("estimated_price_max_cny", "参考最高价_人民币"))
    if price_max < price_min:
        price_min, price_max = price_max, price_min

    source_url = (
        row.get("jd_search_url", "") or row.get("taobao_search_url", "")
        if is_english
        else row.get("京东搜索链接", "") or row.get("淘宝搜索链接", "")
    )

    return (
        product_id,
        category,
        brand,
        model,
        price_min,
        price_max,
        取值("key_specs", "核心规格"),
        取值("socket", "接口/平台"),
        取值("chipset", "芯片组/规格"),
        取值("ram_type", "内存类型"),
        取值("form_factor", "尺寸/规格"),
        _安全转浮点(取值("typical_power_w", "典型功耗_W")),
        取值("compatibility_tags", "兼容标签"),
        取值("data_quality", "数据来源类型"),
        source_url,
        取值("last_checked_date", "更新时间"),
    )


def _安全转浮点(value: str | None) -> float:
    """安全地将字符串转为浮点数；失败时返回 0.0。"""
    try:
        return float(value or 0)
    except ValueError:
        return 0.0


def _行转候选产品(
    row: sqlite3.Row,
    currency_code: str,
    exchange_rate: float,
) -> ProductCandidate:
    """将数据库行转换为 ProductCandidate，价格按汇率从人民币换算为目标货币。"""
    conversion = exchange_rate / 7.25
    price_min = round(row["price_min_cny"] * conversion, 2)
    price_max = round(row["price_max_cny"] * conversion, 2)

    is_seed = "seed" in str(row["source"]).lower() or "种子" in str(row["source"]).lower()
    ratio = 0.70 if is_seed else 0.50
    price = round(price_min + (price_max - price_min) * ratio, 2)

    return ProductCandidate(
        product_id=row["product_id"],
        category=row["category"],
        brand=row["brand"],
        model=row["model"],
        price=price,
        price_min=price_min,
        price_max=price_max,
        currency_code=currency_code,
        specs=row["specs"],
        socket=row["socket"],
        chipset=row["chipset"],
        ram_type=row["ram_type"],
        form_factor=row["form_factor"],
        power_w=row["power_w"],
        compatibility_tags=row["compatibility_tags"],
        source=row["source"],
        source_url=row["source_url"],
        last_checked_date=row["last_checked_date"],
    )


def format_candidate_context(candidates: dict[str, list[ProductCandidate]]) -> str:
    """将候选产品列表格式化为注入 LLM 提示词的 JSON 文本块。"""
    compact = {
        category: [
            {
                "brand": item.brand,
                "model": item.model,
                "price": item.price,
                "price_range": [item.price_min, item.price_max],
                "specs": item.specs,
                "socket": item.socket,
                "ram_type": item.ram_type,
                "form_factor": item.form_factor,
                "power_w": item.power_w,
                "tags": item.compatibility_tags,
                "checked": item.last_checked_date,
            }
            for item in items
        ]
        for category, items in candidates.items()
        if items
    }
    if not compact:
        return ""
    return (
        "优先从以下本地产品数据库候选中选择。不得修改候选型号；"
        "价格使用候选参考价。只有某类别没有候选时才可使用数据库外型号，"
        "并在 reason 中标记『数据库缺失回退』。\n"
        + json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
    )
