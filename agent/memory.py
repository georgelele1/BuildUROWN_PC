"""
agent/memory.py
配置记忆持久化模块：SQLite 存储 + CSV/JSON 导出。

功能：
1. 将每次完成的 BuildRecord 存入 SQLite（builds.db）
2. 查询与新需求相似的历史配置（相同用途 + 相近预算 + 相同分辨率）
3. 将 Top-N 历史配置格式化为上下文，注入智能体提示词（越用越聪明）
4. 导出全部记录为 CSV，或导出单条记录为自包含 JSON（图像以 base64 内嵌）
"""

from __future__ import annotations

import base64
import csv
import json
import logging
import re
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from pydantic import ValidationError

from .models import BuildRecord, BuildResult, EvalResult, HarnessResult, PlanResult

logger = logging.getLogger(__name__)

# 默认数据库路径
_默认数据库 = Path(__file__).resolve().parent.parent / "data" / "builds.db"


# ──────────────────────────────────────────────
# 数据库初始化
# ──────────────────────────────────────────────

def _获取连接(db_path: Path = _默认数据库) -> sqlite3.Connection:
    """创建并返回 SQLite 连接，自动建表。"""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")   # WAL 模式对 Streamlit 多次重跑更安全
    conn.execute("""
        CREATE TABLE IF NOT EXISTS builds (
            record_id       TEXT PRIMARY KEY,
            created_at      TEXT NOT NULL,
            user_input      TEXT NOT NULL,
            currency_code   TEXT NOT NULL DEFAULT 'CNY',
            budget_usd      REAL NOT NULL DEFAULT 0,
            use_case_key    TEXT NOT NULL DEFAULT '',
            resolution_key  TEXT NOT NULL DEFAULT '',
            eval_score      INTEGER NOT NULL DEFAULT 0,
            total_price_usd REAL NOT NULL DEFAULT 0,
            image_filename  TEXT NOT NULL DEFAULT '',
            full_json       TEXT NOT NULL
        )
    """)
    conn.commit()
    return conn


# ──────────────────────────────────────────────
# 标准化辅助函数
# ──────────────────────────────────────────────

_用途别名 = {
    "gaming":  ["游戏", "game", "gaming", "玩游戏", "电竞"],
    "editing": ["剪辑", "edit", "editing", "视频", "video", "after effects", "premiere"],
    "ai_ml":   ["ai", "ml", "机器学习", "deep learning", "训练", "pytorch", "tensorflow"],
    "office":  ["办公", "office", "文档", "word", "excel"],
    "general": ["通用", "general", "日常"],
}


def _标准化用途(text: str) -> str:
    lower = text.lower()
    for key, aliases in _用途别名.items():
        if any(a in lower for a in aliases):
            return key
    return "general"


def _标准化分辨率(text: str) -> str:
    lower = text.lower()
    if "4k" in lower or "2160" in lower:
        return "4K"
    if "1440" in lower or "2k" in lower:
        return "1440p"
    return "1080p"


# ──────────────────────────────────────────────
# 构建记录
# ──────────────────────────────────────────────

def make_record(
    user_input: str,
    plan: PlanResult,
    build: BuildResult,
    evaluation: EvalResult,
    harness: HarnessResult,
    currency_code: str = "CNY",
    currency_symbol: str = "¥",
    exchange_rate: float = 7.25,
    image_path: Optional[str] = None,
    image_prompt: str = "",
    image_style: str = "",
    image_color_theme: str = "",
    usage_metrics: Optional[dict] = None,
) -> BuildRecord:
    """从流水线输出构建完整的 BuildRecord，图像以 base64 内嵌（若有）。"""
    image_b64 = ""
    image_filename = ""
    if image_path:
        p = Path(image_path)
        if p.exists():
            image_b64 = base64.b64encode(p.read_bytes()).decode("utf-8")
            image_filename = p.name

    return BuildRecord(
        record_id=str(uuid.uuid4()),
        created_at=datetime.now(timezone.utc).isoformat(),
        user_input=user_input,
        currency_code=currency_code,
        currency_symbol=currency_symbol,
        exchange_rate=exchange_rate,
        plan=plan,
        build=build,
        evaluation=evaluation,
        harness=harness,
        image_prompt=image_prompt,
        image_style=image_style,
        image_color_theme=image_color_theme,
        image_b64=image_b64,
        image_filename=image_filename,
        use_case_key=_标准化用途(user_input + " " + plan.use_case),
        budget_usd=plan.budget,     # 存储的是用户选择的货币金额，非固定 USD
        resolution_key=_标准化分辨率(user_input + " " + plan.target_resolution),
        eval_score=evaluation.score,
        usage_metrics=usage_metrics or {},
    )


# ──────────────────────────────────────────────
# 存储与加载
# ──────────────────────────────────────────────

def save_record(record: BuildRecord, db_path: Path = _默认数据库) -> None:
    """将 BuildRecord 写入数据库（已存在则覆盖）。"""
    with closing(_获取连接(db_path)) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO builds
              (record_id, created_at, user_input, currency_code, budget_usd,
               use_case_key, resolution_key, eval_score, total_price_usd,
               image_filename, full_json)
            VALUES (?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                record.record_id,
                record.created_at,
                record.user_input,
                record.currency_code,
                record.budget_usd,
                record.use_case_key,
                record.resolution_key,
                record.eval_score,
                record.build.total_price,
                record.image_filename,
                record.model_dump_json(),
            ),
        )
        conn.commit()
    logger.info("已保存配置记录 %s", record.record_id)


def load_record(record_id: str, db_path: Path = _默认数据库) -> Optional[BuildRecord]:
    """按 record_id 加载单条记录；未找到或解析失败时返回 None。"""
    try:
        with closing(_获取连接(db_path)) as conn:
            row = conn.execute(
                "SELECT full_json FROM builds WHERE record_id = ?", (record_id,)
            ).fetchone()
        if row:
            return BuildRecord.model_validate_json(row["full_json"])
    except (sqlite3.Error, ValidationError) as e:
        logger.error("加载记录 %s 失败：%s", record_id, e)
    return None


def load_all_records(db_path: Path = _默认数据库) -> List[BuildRecord]:
    """加载所有记录（按时间倒序），不包含 image_b64 字段以节省内存。"""
    try:
        with closing(_获取连接(db_path)) as conn:
            rows = conn.execute(
                "SELECT full_json FROM builds ORDER BY created_at DESC"
            ).fetchall()
        return _解析记录列表(rows)
    except sqlite3.Error as e:
        logger.error("加载全部记录失败：%s", e)
        return []


def _解析记录列表(rows: list[sqlite3.Row]) -> List[BuildRecord]:
    """将数据库行解析为 BuildRecord 列表，跳过格式损坏的记录。"""
    records = []
    for row in rows:
        try:
            record = BuildRecord.model_validate_json(row["full_json"])
        except ValidationError as exc:
            logger.warning("跳过格式损坏的记录：%s", exc)
            continue
        record.image_b64 = ""   # 清空 base64 图像，避免内存占用过大
        records.append(record)
    return records


# ──────────────────────────────────────────────
# 相似配置检索（注入智能体上下文的"记忆"）
# ──────────────────────────────────────────────

def find_similar_builds(
    user_input: str,
    plan: PlanResult,
    currency_code: str = "CNY",
    top_n: int = 3,
    db_path: Path = _默认数据库,
) -> List[BuildRecord]:
    """
    查询与当前需求相似的历史配置：
    - 相同用途分类
    - 预算在 ±60% 范围内
    - 相同目标分辨率
    - 相同货币
    按评分倒序返回前 top_n 条。
    """
    use_case  = _标准化用途(user_input + " " + plan.use_case)
    resolution = _标准化分辨率(user_input + " " + plan.target_resolution)
    budget_lo = plan.budget * 0.6
    budget_hi = plan.budget * 1.6

    try:
        with closing(_获取连接(db_path)) as conn:
            rows = conn.execute(
                """
                SELECT full_json FROM builds
                WHERE use_case_key = ?
                  AND resolution_key = ?
                  AND currency_code = ?
                  AND budget_usd BETWEEN ? AND ?
                ORDER BY eval_score DESC, created_at DESC
                LIMIT ?
                """,
                (use_case, resolution, currency_code, budget_lo, budget_hi, top_n),
            ).fetchall()
        return _解析记录列表(rows)
    except sqlite3.Error as e:
        logger.error("相似配置查询失败：%s", e)
        return []


def format_memory_context(similar: List[BuildRecord]) -> str:
    """将历史配置格式化为注入智能体提示词的参考文本块。"""
    if not similar:
        return ""

    lines = ["以下是过去相似配置的参考（用途、预算、分辨率相同），请参考其零件选择和价格：\n"]
    for i, rec in enumerate(similar, 1):
        lines.append(f"【参考配置 {i}】{rec.build.build_name} | 评分 {rec.eval_score}/10")
        lines.append(
            f"  用途：{rec.build.target_use_case} | "
            f"预算：{rec.currency_symbol}{rec.plan.budget:,.0f} | "
            f"总价：{rec.currency_symbol}{rec.build.total_price:,.0f}"
        )
        for comp in rec.build.components:
            lines.append(
                f"  - {comp.category}: {comp.brand} {comp.name} × {comp.quantity}  "
                f"{rec.currency_symbol}{comp.price:,.0f}/件，"
                f"小计 {rec.currency_symbol}{comp.line_total:,.0f}"
            )
        lines.append("")
    return "\n".join(lines)


# ──────────────────────────────────────────────
# 导出工具
# ──────────────────────────────────────────────

def export_record_json(record: BuildRecord, output_path: str) -> str:
    """将单条记录导出为自包含 JSON 文件（图像以 base64 内嵌）。"""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(record.model_dump_json(indent=2), encoding="utf-8")
    logger.info("已导出记录 JSON → %s", out)
    return str(out)


def export_all_csv(output_path: str, db_path: Path = _默认数据库) -> str:
    """
    将所有配置记录导出为扁平 CSV（每行一个配件）。
    使用 utf-8-sig 编码以兼容 Excel 直接打开。
    """
    records = load_all_records(db_path)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    字段名 = [
        "record_id", "created_at", "user_input", "currency_code",
        "budget_usd", "use_case_key", "resolution_key",
        "eval_score", "total_price_usd",
        "category", "brand", "name", "quantity",
        "unit_price", "line_total", "specs",
        "image_filename",
    ]

    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=字段名)
        writer.writeheader()
        for rec in records:
            基础信息 = {
                "record_id":       rec.record_id,
                "created_at":      rec.created_at,
                "user_input":      rec.user_input,
                "currency_code":   rec.currency_code,
                "budget_usd":      rec.budget_usd,
                "use_case_key":    rec.use_case_key,
                "resolution_key":  rec.resolution_key,
                "eval_score":      rec.eval_score,
                "total_price_usd": rec.build.total_price,
                "image_filename":  rec.image_filename,
            }
            for comp in rec.build.components:
                writer.writerow({
                    **基础信息,
                    "category":   comp.category,
                    "brand":      comp.brand,
                    "name":       comp.name,
                    "quantity":   comp.quantity,
                    "unit_price": comp.price,
                    "line_total": comp.line_total,
                    "specs":      comp.specs,
                })

    logger.info("已导出 CSV → %s（%d 条记录）", out, len(records))
    return str(out)


def get_stats(db_path: Path = _默认数据库) -> dict:
    """返回数据库的快速统计信息，用于侧边栏展示。"""
    try:
        with closing(_获取连接(db_path)) as conn:
            total = conn.execute("SELECT COUNT(*) FROM builds").fetchone()[0]
            by_case = conn.execute(
                "SELECT use_case_key, COUNT(*) as n FROM builds GROUP BY use_case_key ORDER BY n DESC"
            ).fetchall()
            avg_score = conn.execute("SELECT AVG(eval_score) FROM builds").fetchone()[0]
        return {
            "total_builds": total,
            "avg_score":    round(avg_score or 0, 1),
            "by_use_case":  {row["use_case_key"]: row["n"] for row in by_case},
        }
    except sqlite3.Error:
        return {"total_builds": 0, "avg_score": 0, "by_use_case": {}}
