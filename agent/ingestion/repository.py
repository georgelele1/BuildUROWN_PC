"""
agent/ingestion/repository.py
SQLite 持久化层：管理爬取状态、产品观测记录和目录数据写入。
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from .matcher import OfficialProduct, rank_candidates
from .models import MarketplaceCandidate, ProductObservation, SourceConfig


def utc_now() -> str:
    """返回当前 UTC 时间的 ISO 格式字符串（精确到秒）。"""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class IngestionRepository:
    """产品数据入库仓库：负责爬取记录、官方产品、电商候选商品的 CRUD 操作。"""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._初始化数据库()

    def _连接(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _初始化数据库(self) -> None:
        """创建所有需要的表和索引（幂等操作）。"""
        with closing(self._连接()) as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS crawl_runs (
                    run_id        INTEGER PRIMARY KEY AUTOINCREMENT,
                    started_at    TEXT NOT NULL,
                    finished_at   TEXT NOT NULL DEFAULT '',
                    status        TEXT NOT NULL DEFAULT 'running',
                    fetched_count INTEGER NOT NULL DEFAULT 0,
                    updated_count INTEGER NOT NULL DEFAULT 0,
                    failed_count  INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS crawl_sources (
                    source_id       TEXT PRIMARY KEY,
                    url             TEXT NOT NULL,
                    category        TEXT NOT NULL,
                    adapter         TEXT NOT NULL,
                    enabled         INTEGER NOT NULL DEFAULT 1,
                    etag            TEXT NOT NULL DEFAULT '',
                    last_modified   TEXT NOT NULL DEFAULT '',
                    last_success_at TEXT NOT NULL DEFAULT '',
                    last_error      TEXT NOT NULL DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS crawl_pages (
                    page_id      INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id       INTEGER NOT NULL,
                    source_id    TEXT NOT NULL,
                    fetched_at   TEXT NOT NULL,
                    status_code  INTEGER NOT NULL,
                    content_hash TEXT NOT NULL DEFAULT '',
                    content_type TEXT NOT NULL DEFAULT '',
                    body         TEXT NOT NULL DEFAULT '',
                    parse_status TEXT NOT NULL DEFAULT '',
                    error        TEXT NOT NULL DEFAULT '',
                    FOREIGN KEY(run_id) REFERENCES crawl_runs(run_id)
                );

                CREATE TABLE IF NOT EXISTS product_observations (
                    observation_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id         INTEGER NOT NULL,
                    source_id      TEXT NOT NULL,
                    observed_at    TEXT NOT NULL,
                    category       TEXT NOT NULL,
                    brand          TEXT NOT NULL,
                    model          TEXT NOT NULL,
                    product_id     TEXT NOT NULL DEFAULT '',
                    price          REAL,
                    currency       TEXT NOT NULL,
                    availability   TEXT NOT NULL DEFAULT '',
                    specs          TEXT NOT NULL DEFAULT '',
                    raw_json       TEXT NOT NULL DEFAULT '',
                    FOREIGN KEY(run_id) REFERENCES crawl_runs(run_id)
                );

                CREATE TABLE IF NOT EXISTS product_prices (
                    price_id     INTEGER PRIMARY KEY AUTOINCREMENT,
                    product_id   TEXT NOT NULL,
                    source_id    TEXT NOT NULL,
                    observed_at  TEXT NOT NULL,
                    price_cny    REAL NOT NULL,
                    availability TEXT NOT NULL DEFAULT ''
                );

                CREATE INDEX IF NOT EXISTS idx_prices_product_time
                ON product_prices(product_id, observed_at DESC);

                CREATE TABLE IF NOT EXISTS official_products (
                    official_product_id TEXT PRIMARY KEY,
                    brand               TEXT NOT NULL,
                    model               TEXT NOT NULL,
                    category            TEXT NOT NULL,
                    specs               TEXT NOT NULL DEFAULT '',
                    attributes_json     TEXT NOT NULL DEFAULT '{}',
                    source_url          TEXT NOT NULL DEFAULT '',
                    source_id           TEXT NOT NULL DEFAULT '',
                    updated_at          TEXT NOT NULL,
                    UNIQUE(category, brand, model)
                );

                CREATE TABLE IF NOT EXISTS marketplace_candidates (
                    platform        TEXT NOT NULL,
                    sku             TEXT NOT NULL,
                    title           TEXT NOT NULL,
                    product_url     TEXT NOT NULL,
                    category        TEXT NOT NULL,
                    brand           TEXT NOT NULL DEFAULT '',
                    seller          TEXT NOT NULL DEFAULT '',
                    price           REAL,
                    currency        TEXT NOT NULL DEFAULT 'CNY',
                    availability    TEXT NOT NULL DEFAULT '',
                    image_url       TEXT NOT NULL DEFAULT '',
                    attributes_json TEXT NOT NULL DEFAULT '{}',
                    observed_at     TEXT NOT NULL,
                    PRIMARY KEY(platform, sku)
                );

                CREATE TABLE IF NOT EXISTS product_mappings (
                    official_product_id TEXT NOT NULL,
                    platform            TEXT NOT NULL,
                    sku                 TEXT NOT NULL,
                    score               INTEGER NOT NULL,
                    status              TEXT NOT NULL,
                    reasons_json        TEXT NOT NULL DEFAULT '[]',
                    reviewed_by         TEXT NOT NULL DEFAULT '',
                    reviewed_at         TEXT NOT NULL DEFAULT '',
                    updated_at          TEXT NOT NULL,
                    PRIMARY KEY(official_product_id, platform, sku),
                    FOREIGN KEY(official_product_id)
                        REFERENCES official_products(official_product_id)
                );

                CREATE INDEX IF NOT EXISTS idx_mappings_status
                ON product_mappings(status, score DESC);
            """)
            conn.commit()

    # ──────────────────────────────────────────────
    # 官方产品管理
    # ──────────────────────────────────────────────

    def upsert_official_product(
        self,
        observation: ProductObservation,
        dry_run: bool = False,
    ) -> str:
        """写入或更新官方产品记录，返回 product_id。dry_run=True 时只返回 ID 不写入。"""
        product_id = observation.product_id or self._生成稳定ID(observation)
        if not observation.category or not observation.brand or not observation.model:
            raise ValueError("category、brand 和 model 为必填字段")
        if dry_run:
            return product_id

        # 合并标准字段和自定义属性
        attributes = dict(observation.attributes)
        标准属性 = {
            "socket":      observation.socket,
            "chipset":     observation.chipset,
            "ram_type":    observation.ram_type,
            "form_factor": observation.form_factor,
            "power_w":     str(observation.power_w) if observation.power_w else "",
        }
        attributes.update({k: v for k, v in 标准属性.items() if v})
        attributes = {k: v for k, v in attributes.items() if v}

        with closing(self._连接()) as conn:
            # 按 ID 或 category+brand+model 查找已有记录
            existing = conn.execute(
                """
                SELECT official_product_id FROM official_products
                WHERE official_product_id = ?
                   OR (category = ? AND lower(brand) = lower(?) AND lower(model) = lower(?))
                LIMIT 1
                """,
                (product_id, observation.category, observation.brand, observation.model),
            ).fetchone()
            stored_id = str(existing["official_product_id"]) if existing else product_id

            conn.execute(
                """
                INSERT INTO official_products(
                    official_product_id, brand, model, category, specs,
                    attributes_json, source_url, source_id, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(official_product_id) DO UPDATE SET
                    brand = excluded.brand,
                    model = excluded.model,
                    category = excluded.category,
                    specs = CASE WHEN excluded.specs != '' THEN excluded.specs
                                 ELSE official_products.specs END,
                    attributes_json = CASE
                        WHEN excluded.attributes_json != '{}'
                        THEN excluded.attributes_json
                        ELSE official_products.attributes_json END,
                    source_url = excluded.source_url,
                    source_id  = excluded.source_id,
                    updated_at = excluded.updated_at
                """,
                (
                    stored_id, observation.brand, observation.model, observation.category,
                    observation.specs, json.dumps(attributes, ensure_ascii=False),
                    observation.source_url, observation.source_id, utc_now(),
                ),
            )
            conn.commit()
        return stored_id

    # ──────────────────────────────────────────────
    # 电商候选商品管理
    # ──────────────────────────────────────────────

    def ingest_marketplace_candidates(self, candidates: list[MarketplaceCandidate]) -> int:
        """批量写入电商候选商品（已存在则覆盖），返回写入数量。"""
        observed_at = utc_now()
        with closing(self._连接()) as conn:
            for c in candidates:
                conn.execute(
                    """
                    INSERT INTO marketplace_candidates(
                        platform, sku, title, product_url, category, brand,
                        seller, price, currency, availability, image_url,
                        attributes_json, observed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(platform, sku) DO UPDATE SET
                        title = excluded.title, product_url = excluded.product_url,
                        category = excluded.category, brand = excluded.brand,
                        seller = excluded.seller, price = excluded.price,
                        currency = excluded.currency, availability = excluded.availability,
                        image_url = excluded.image_url,
                        attributes_json = excluded.attributes_json,
                        observed_at = excluded.observed_at
                    """,
                    (
                        c.platform, c.sku, c.title, c.product_url, c.category,
                        c.brand, c.seller, c.price, c.currency, c.availability,
                        c.image_url, json.dumps(c.attributes, ensure_ascii=False), observed_at,
                    ),
                )
            conn.commit()
        return len(candidates)

    def match_marketplace_candidates(self, platform: str = "") -> dict[str, int]:
        """
        对所有官方产品与电商候选商品进行匹配评分，写入 product_mappings 表。
        已人工审核的记录（approved/rejected_manual）不会被自动覆盖。
        返回各状态的计数统计。
        """
        counts = {"confirmed": 0, "review": 0, "rejected": 0}

        with closing(self._连接()) as conn:
            official_rows = conn.execute(
                "SELECT * FROM official_products ORDER BY official_product_id"
            ).fetchall()

            # 查询候选商品（可按平台过滤）
            if platform:
                candidate_rows = conn.execute(
                    "SELECT * FROM marketplace_candidates WHERE platform = ?",
                    (platform.lower(),),
                ).fetchall()
            else:
                candidate_rows = conn.execute("SELECT * FROM marketplace_candidates").fetchall()

            candidates = [_行转候选商品(row) for row in candidate_rows]

            # 按类别分组，提升匹配效率
            按类别分组: dict[str, list[MarketplaceCandidate]] = {}
            for c in candidates:
                按类别分组.setdefault(c.category.casefold(), []).append(c)

            for row in official_rows:
                official = OfficialProduct(
                    product_id=str(row["official_product_id"]),
                    brand=str(row["brand"]),
                    model=str(row["model"]),
                    category=str(row["category"]),
                    specs=str(row["specs"]),
                    attributes=json.loads(row["attributes_json"] or "{}"),
                )
                # 优先使用同类别候选，若无则使用全部候选
                同类别候选 = [
                    c for c in 按类别分组.get(official.category.casefold(), candidates)
                    if not platform or c.platform == platform.lower()
                ]

                for decision in rank_candidates(official, 同类别候选):
                    # 已人工审核的状态不被覆盖
                    existing = conn.execute(
                        "SELECT status FROM product_mappings "
                        "WHERE official_product_id = ? AND platform = ? AND sku = ?",
                        (decision.official_product_id, decision.platform, decision.sku),
                    ).fetchone()
                    status = (
                        str(existing["status"])
                        if existing and str(existing["status"]) in ("approved", "rejected_manual")
                        else decision.status
                    )
                    conn.execute(
                        """
                        INSERT INTO product_mappings(
                            official_product_id, platform, sku, score, status,
                            reasons_json, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(official_product_id, platform, sku) DO UPDATE SET
                            score = excluded.score,
                            status = CASE
                                WHEN product_mappings.status IN ('approved', 'rejected_manual')
                                THEN product_mappings.status
                                ELSE excluded.status END,
                            reasons_json = excluded.reasons_json,
                            updated_at   = excluded.updated_at
                        """,
                        (
                            decision.official_product_id, decision.platform, decision.sku,
                            decision.score, status,
                            json.dumps(decision.reasons, ensure_ascii=False), utc_now(),
                        ),
                    )
                    if status in counts:
                        counts[status] += 1
            conn.commit()
        return counts

    def list_review_queue(self, limit: int = 100) -> list[dict]:
        """列出待人工审核的匹配记录（状态为 review，按分数倒序）。"""
        with closing(self._连接()) as conn:
            rows = conn.execute(
                """
                SELECT
                    m.official_product_id, o.brand AS official_brand,
                    o.model AS official_model, o.category AS official_category,
                    m.platform, m.sku, c.title, c.product_url, c.seller,
                    c.price, c.currency, c.image_url, m.score, m.status,
                    m.reasons_json
                FROM product_mappings m
                JOIN official_products o ON o.official_product_id = m.official_product_id
                JOIN marketplace_candidates c ON c.platform = m.platform AND c.sku = m.sku
                WHERE m.status = 'review'
                ORDER BY m.score DESC, m.updated_at DESC
                LIMIT ?
                """,
                (max(limit, 1),),
            ).fetchall()
            return [
                {**dict(row), "reasons": json.loads(row["reasons_json"] or "[]")}
                for row in rows
            ]

    def review_mapping(
        self,
        official_product_id: str,
        platform: str,
        sku: str,
        approved: bool,
        reviewer: str = "manual",
    ) -> None:
        """人工审核一条匹配记录：approved=True 时设为 approved，否则设为 rejected_manual。"""
        status = "approved" if approved else "rejected_manual"
        with closing(self._连接()) as conn:
            cursor = conn.execute(
                """
                UPDATE product_mappings
                SET status = ?, reviewed_by = ?, reviewed_at = ?, updated_at = ?
                WHERE official_product_id = ? AND platform = ? AND sku = ?
                """,
                (status, reviewer, utc_now(), utc_now(), official_product_id, platform.lower(), sku),
            )
            if cursor.rowcount != 1:
                raise ValueError("未找到该匹配记录")
            conn.commit()

    def apply_confirmed_prices(self, exchange_rates: dict[str, float] | None = None) -> int:
        """将已确认（confirmed/approved）的电商价格写入产品目录，返回更新数量。"""
        rates = {"USD": 7.25, **(exchange_rates or {})}
        updated = 0

        with closing(self._连接()) as conn:
            rows = conn.execute(
                """
                SELECT m.official_product_id, m.platform, m.sku,
                       c.price, c.currency, c.availability, c.seller,
                       c.product_url, o.brand, o.model, o.category, o.specs,
                       o.attributes_json
                FROM product_mappings m
                JOIN marketplace_candidates c ON c.platform = m.platform AND c.sku = m.sku
                JOIN official_products o ON o.official_product_id = m.official_product_id
                WHERE m.status IN ('confirmed', 'approved')
                  AND c.price IS NOT NULL
                """
            ).fetchall()

        run_id = self.start_run()
        for row in rows:
            attributes = json.loads(row["attributes_json"] or "{}")
            observation = ProductObservation(
                source_id=f"{row['platform']}:{row['sku']}",
                source_url=str(row["product_url"]),
                category=str(row["category"]),
                brand=str(row["brand"]),
                model=str(row["model"]),
                product_id=str(row["official_product_id"]),
                price=float(row["price"]),
                currency=str(row["currency"]),
                availability=str(row["availability"]),
                specs=str(row["specs"]),
                socket=str(attributes.get("socket", "")),
                chipset=str(attributes.get("chipset", "")),
                ram_type=str(attributes.get("ram_type", "")),
                form_factor=str(attributes.get("form_factor", "")),
                power_w=float(attributes.get("power_w") or 0),
                attributes=attributes,
                raw_data={"platform": row["platform"], "sku": row["sku"], "seller": row["seller"]},
            )
            self.promote(run_id, observation, rates)
            updated += 1

        self.finish_run(run_id, updated, updated, 0)
        return updated

    # ──────────────────────────────────────────────
    # 爬取运行记录管理
    # ──────────────────────────────────────────────

    def start_run(self) -> int:
        """开始一次新的爬取运行，返回 run_id。"""
        with closing(self._连接()) as conn:
            cursor = conn.execute(
                "INSERT INTO crawl_runs(started_at) VALUES (?)", (utc_now(),)
            )
            conn.commit()
            return int(cursor.lastrowid)

    def finish_run(self, run_id: int, fetched: int, updated: int, failed: int) -> None:
        """标记爬取运行完成，写入统计数据。"""
        status = "success" if failed == 0 else "partial"
        with closing(self._连接()) as conn:
            conn.execute(
                """
                UPDATE crawl_runs
                SET finished_at = ?, status = ?, fetched_count = ?,
                    updated_count = ?, failed_count = ?
                WHERE run_id = ?
                """,
                (utc_now(), status, fetched, updated, failed, run_id),
            )
            conn.commit()

    def register_source(self, source: SourceConfig) -> tuple[str, str]:
        """注册或更新数据源配置，返回已存储的 (etag, last_modified)。"""
        with closing(self._连接()) as conn:
            conn.execute(
                """
                INSERT INTO crawl_sources(source_id, url, category, adapter, enabled)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(source_id) DO UPDATE SET
                    url = excluded.url, category = excluded.category,
                    adapter = excluded.adapter, enabled = excluded.enabled
                """,
                (source.source_id, source.url, source.category, source.adapter, int(source.enabled)),
            )
            row = conn.execute(
                "SELECT etag, last_modified FROM crawl_sources WHERE source_id = ?",
                (source.source_id,),
            ).fetchone()
            conn.commit()
            return str(row["etag"]), str(row["last_modified"])

    def record_page(
        self,
        run_id: int,
        source: SourceConfig,
        status_code: int,
        body: str,
        content_type: str,
        parse_status: str,
        error: str = "",
    ) -> None:
        """记录一次页面抓取结果。"""
        content_hash = hashlib.sha256(body.encode("utf-8")).hexdigest() if body else ""
        with closing(self._连接()) as conn:
            conn.execute(
                """
                INSERT INTO crawl_pages(
                    run_id, source_id, fetched_at, status_code, content_hash,
                    content_type, body, parse_status, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (run_id, source.source_id, utc_now(), status_code,
                 content_hash, content_type, body, parse_status, error),
            )
            conn.commit()

    def mark_source_success(self, source_id: str, etag: str, last_modified: str) -> None:
        """标记数据源本次抓取成功，更新 ETag 和 Last-Modified。"""
        with closing(self._连接()) as conn:
            conn.execute(
                """
                UPDATE crawl_sources
                SET etag = ?, last_modified = ?, last_success_at = ?, last_error = ''
                WHERE source_id = ?
                """,
                (etag, last_modified, utc_now(), source_id),
            )
            conn.commit()

    def mark_source_error(self, source_id: str, error: str) -> None:
        """标记数据源本次抓取失败，记录错误信息（截断至 1000 字符）。"""
        with closing(self._连接()) as conn:
            conn.execute(
                "UPDATE crawl_sources SET last_error = ? WHERE source_id = ?",
                (error[:1000], source_id),
            )
            conn.commit()

    def promote(
        self,
        run_id: int,
        observation: ProductObservation,
        exchange_rates: dict[str, float],
        dry_run: bool = False,
    ) -> bool:
        """
        将爬取到的产品观测记录写入产品目录（products 表）。
        会自动计算历史价格区间（min/max），并更新产品规格。
        dry_run=True 时只验证不写入。
        """
        price_cny = self._换算CNY价格(observation, exchange_rates)
        product_id = observation.product_id or self._生成稳定ID(observation)

        if not observation.category or not observation.brand or not observation.model:
            raise ValueError("category、brand 和 model 为必填字段")
        if observation.price is not None and price_cny is None:
            raise ValueError(f"缺少 {observation.currency} 的汇率")
        if dry_run:
            return True

        observed_at = utc_now()
        with closing(self._连接()) as conn:
            existing = conn.execute(
                """
                SELECT product_id, price_min_cny, price_max_cny FROM products
                WHERE product_id = ?
                   OR (category = ? AND lower(brand) = lower(?) AND lower(model) = lower(?))
                LIMIT 1
                """,
                (product_id, observation.category, observation.brand, observation.model),
            ).fetchone()

            stored_id = str(existing["product_id"]) if existing else product_id
            old_min = float(existing["price_min_cny"]) if existing else 0
            old_max = float(existing["price_max_cny"]) if existing else 0

            # 记录本次观测
            conn.execute(
                """
                INSERT INTO product_observations(
                    run_id, source_id, observed_at, category, brand, model,
                    product_id, price, currency, availability, specs, raw_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id, observation.source_id, observed_at,
                    observation.category, observation.brand, observation.model,
                    stored_id, observation.price, observation.currency,
                    observation.availability, observation.specs,
                    json.dumps(observation.raw_data, ensure_ascii=False),
                ),
            )

            # 记录价格历史
            if price_cny is not None:
                conn.execute(
                    """
                    INSERT INTO product_prices(
                        product_id, source_id, observed_at, price_cny, availability
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (stored_id, observation.source_id, observed_at, price_cny, observation.availability),
                )

            # 重新计算价格区间（取最近 20 次历史记录）
            recent = conn.execute(
                """
                SELECT price_cny FROM product_prices
                WHERE product_id = ?
                ORDER BY observed_at DESC, price_id DESC
                LIMIT 20
                """,
                (stored_id,),
            ).fetchall()
            价格历史 = [float(r["price_cny"]) for r in recent]
            price_min = min(价格历史) if 价格历史 else old_min
            price_max = max(价格历史) if 价格历史 else old_max

            if not existing and price_cny is None:
                raise ValueError("新产品必须提供有效价格")

            # 写入/更新产品目录
            conn.execute(
                """
                INSERT INTO products(
                    product_id, category, brand, model, price_min_cny,
                    price_max_cny, specs, socket, chipset, ram_type,
                    form_factor, power_w, compatibility_tags, source,
                    source_url, last_checked_date, data_status, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(product_id) DO UPDATE SET
                    category = excluded.category,
                    brand = excluded.brand,
                    model = excluded.model,
                    price_min_cny = excluded.price_min_cny,
                    price_max_cny = excluded.price_max_cny,
                    specs         = CASE WHEN excluded.specs        != '' THEN excluded.specs        ELSE products.specs END,
                    socket        = CASE WHEN excluded.socket       != '' THEN excluded.socket       ELSE products.socket END,
                    chipset       = CASE WHEN excluded.chipset      != '' THEN excluded.chipset      ELSE products.chipset END,
                    ram_type      = CASE WHEN excluded.ram_type     != '' THEN excluded.ram_type     ELSE products.ram_type END,
                    form_factor   = CASE WHEN excluded.form_factor  != '' THEN excluded.form_factor  ELSE products.form_factor END,
                    power_w       = CASE WHEN excluded.power_w       > 0  THEN excluded.power_w       ELSE products.power_w END,
                    compatibility_tags = CASE
                        WHEN excluded.compatibility_tags != '' THEN excluded.compatibility_tags
                        ELSE products.compatibility_tags END,
                    source            = excluded.source,
                    source_url        = excluded.source_url,
                    last_checked_date = excluded.last_checked_date,
                    data_status       = 'active',
                    updated_at        = excluded.updated_at
                """,
                (
                    stored_id, observation.category, observation.brand, observation.model,
                    price_min, price_max, observation.specs, observation.socket,
                    observation.chipset, observation.ram_type, observation.form_factor,
                    observation.power_w, observation.compatibility_tags,
                    f"crawler:{observation.source_id}", observation.source_url,
                    observed_at[:10], "active", observed_at,
                ),
            )
            conn.commit()
        return True

    # ──────────────────────────────────────────────
    # 内部辅助方法
    # ──────────────────────────────────────────────

    @staticmethod
    def _换算CNY价格(observation: ProductObservation, exchange_rates: dict[str, float]) -> float | None:
        """将观测价格换算为人民币；货币未知时返回 None。"""
        if observation.price is None:
            return None
        currency = observation.currency.upper()
        if currency == "CNY":
            return round(observation.price, 2)
        rate = exchange_rates.get(currency)
        return round(observation.price * rate, 2) if rate else None

    @staticmethod
    def _生成稳定ID(observation: ProductObservation) -> str:
        """基于 category+brand+model 生成稳定的产品 ID（SHA-1 前 16 位）。"""
        identity = "|".join((
            observation.category.lower(),
            observation.brand.lower(),
            observation.model.lower(),
        ))
        digest = hashlib.sha1(identity.encode("utf-8")).hexdigest()[:16]
        return f"crawl-{digest}"


def _行转候选商品(row: sqlite3.Row) -> MarketplaceCandidate:
    """将数据库行转换为 MarketplaceCandidate 对象。"""
    return MarketplaceCandidate(
        platform=str(row["platform"]),
        sku=str(row["sku"]),
        title=str(row["title"]),
        product_url=str(row["product_url"]),
        category=str(row["category"]),
        brand=str(row["brand"]),
        seller=str(row["seller"]),
        price=float(row["price"]) if row["price"] is not None else None,
        currency=str(row["currency"]),
        availability=str(row["availability"]),
        image_url=str(row["image_url"]),
        attributes=json.loads(row["attributes_json"] or "{}"),
    )
