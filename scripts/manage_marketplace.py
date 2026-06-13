"""
scripts/manage_marketplace.py
电商候选商品管理工具：导入、匹配、人工审核、应用价格。

子命令：
  import-official    从 JSON 导入官方产品规格
  import-candidates  从 JSON 导入电商候选商品
  match              对所有官方产品与候选商品进行评分匹配
  review-list        列出待人工审核的匹配记录
  approve            通过一条匹配记录
  reject             拒绝一条匹配记录
  apply-prices       将已确认的候选价格写入产品目录

用法示例：
  python scripts/manage_marketplace.py match
  python scripts/manage_marketplace.py review-list --limit 50
  python scripts/manage_marketplace.py approve official-001 jd 123456
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.ingestion import IngestionRepository, MarketplaceCandidate, ProductObservation
from agent.product_catalog import ProductCatalog


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db", type=Path,
        default=PROJECT_ROOT / "data" / "products.db",
        help="产品数据库路径",
    )
    子命令 = parser.add_subparsers(dest="command", required=True)

    # import-official：导入官方产品规格
    p = 子命令.add_parser("import-official", help="从 JSON 导入官方产品规格")
    p.add_argument("input", type=Path, help="包含 official_products 列表的 JSON 文件")

    # import-candidates：导入电商候选商品
    p = 子命令.add_parser("import-candidates", help="从 JSON 导入电商候选商品")
    p.add_argument("input", type=Path, help="包含 candidates 列表的 JSON 文件")

    # match：执行评分匹配
    p = 子命令.add_parser("match", help="对所有官方产品与候选商品进行评分匹配")
    p.add_argument("--platform", default="", help="只匹配指定平台（如 jd / taobao）")

    # review-list：查看待审核列表
    p = 子命令.add_parser("review-list", help="列出待人工审核的匹配记录")
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--output", type=Path, help="将结果导出为 JSON 文件")

    # approve / reject：人工审核
    for cmd in ("approve", "reject"):
        p = 子命令.add_parser(cmd, help=f"{'通过' if cmd == 'approve' else '拒绝'}一条匹配记录")
        p.add_argument("official_product_id")
        p.add_argument("platform")
        p.add_argument("sku")
        p.add_argument("--reviewer", default="manual")

    # apply-prices：将已确认价格写入目录
    p = 子命令.add_parser("apply-prices", help="将已确认的候选价格写入产品目录")
    p.add_argument("--rates", type=Path, help="可选：货币→人民币汇率 JSON 文件")

    args = parser.parse_args()

    # 初始化数据库
    ProductCatalog(args.db)
    repo = IngestionRepository(args.db)

    if args.command == "import-official":
        data = json.loads(args.input.read_text(encoding="utf-8-sig"))
        列表 = data.get("official_products", data) if isinstance(data, dict) else data
        ids = [repo.upsert_official_product(_构建官方产品观测(v)) for v in 列表]
        result = {"imported": len(ids), "product_ids": ids}

    elif args.command == "import-candidates":
        data = json.loads(args.input.read_text(encoding="utf-8-sig"))
        列表 = data.get("candidates", data) if isinstance(data, dict) else data
        candidates = [MarketplaceCandidate.from_dict(v) for v in 列表]
        result = {"imported": repo.ingest_marketplace_candidates(candidates)}

    elif args.command == "match":
        result = repo.match_marketplace_candidates(args.platform)

    elif args.command == "review-list":
        result = repo.list_review_queue(args.limit)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    elif args.command in ("approve", "reject"):
        repo.review_mapping(
            args.official_product_id, args.platform, args.sku,
            approved=(args.command == "approve"),
            reviewer=args.reviewer,
        )
        result = {"status": "approved" if args.command == "approve" else "rejected"}

    else:  # apply-prices
        rates = json.loads(args.rates.read_text(encoding="utf-8-sig")) if args.rates else {}
        result = {"updated": repo.apply_confirmed_prices(rates)}

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _构建官方产品观测(value: dict) -> ProductObservation:
    """从字典构造官方产品的 ProductObservation，缺少必填字段时抛出异常。"""
    必填字段 = ("product_id", "brand", "model", "category")
    缺失字段 = [k for k in 必填字段 if not str(value.get(k, "")).strip()]
    if 缺失字段:
        raise ValueError(f"官方产品缺少必填字段：{', '.join(缺失字段)}")

    attributes = dict(value.get("attributes", {}))
    return ProductObservation(
        source_id=str(value.get("source_id", "official-import")),
        source_url=str(value.get("source_url", "")),
        category=str(value["category"]),
        brand=str(value["brand"]),
        model=str(value["model"]),
        product_id=str(value["product_id"]),
        specs=str(value.get("specs", "")),
        socket=str(attributes.get("socket", "")),
        chipset=str(attributes.get("chipset", "")),
        ram_type=str(attributes.get("ram_type", "")),
        form_factor=str(attributes.get("form_factor", "")),
        power_w=float(attributes.get("power_w") or 0),
        compatibility_tags=str(value.get("compatibility_tags", "")),
        attributes={str(k): str(v) for k, v in attributes.items()},
        raw_data=value,
    )


if __name__ == "__main__":
    raise SystemExit(main())
