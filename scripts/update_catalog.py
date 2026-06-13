"""
scripts/update_catalog.py
离线产品目录更新脚本：从 JSON 配置文件中读取数据源列表，依次抓取并写入数据库。

用法示例：
  python scripts/update_catalog.py
  python scripts/update_catalog.py --config data/crawl_sources.json --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# 将项目根目录加入模块搜索路径，支持直接运行此脚本
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.ingestion import CatalogCrawler, IngestionRepository, SourceConfig
from agent.ingestion.fetcher import HttpFetcher
from agent.product_catalog import ProductCatalog


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path,
        default=PROJECT_ROOT / "data" / "crawl_sources.json",
        help="数据源配置文件路径（JSON）",
    )
    parser.add_argument(
        "--db", type=Path,
        default=PROJECT_ROOT / "data" / "products.db",
        help="产品数据库路径",
    )
    parser.add_argument("--delay",   type=float, default=1.0,  help="同一域名请求间隔（秒）")
    parser.add_argument("--timeout", type=float, default=20.0, help="单次请求超时（秒）")
    parser.add_argument("--dry-run", action="store_true",      help="只解析不写入数据库")
    args = parser.parse_args()

    # 读取配置：数据源列表 + 汇率
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    sources = [SourceConfig.from_dict(v) for v in config.get("sources", [])]
    rates = {
        str(k).upper(): float(v)
        for k, v in config.get("exchange_rates_to_cny", {}).items()
    }

    # 初始化数据库（首次运行时建表）
    ProductCatalog(args.db)
    repository = IngestionRepository(args.db)
    crawler = CatalogCrawler(
        repository,
        HttpFetcher(
            delay_seconds=max(args.delay, 0),
            timeout_seconds=max(args.timeout, 1),
        ),
    )

    summary = crawler.run(sources, rates, dry_run=args.dry_run)
    print(json.dumps(summary.__dict__, ensure_ascii=False, indent=2))
    return 1 if summary.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
