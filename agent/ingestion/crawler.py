"""
agent/ingestion/crawler.py
爬取协调器：按数据源列表依次抓取、解析、入库。

执行流程（每个数据源）：
  1. 注册数据源，取上次缓存的 ETag / Last-Modified
  2. 发起 HTTP 请求；若服务器返回 304 则跳过解析
  3. 按 adapter 类型解析页面（jsonld / lianli）
  4. 按 source_role 写入官方产品表或产品目录
  5. 更新爬取状态；失败时记录错误并继续下一条
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from .adapters import 联力Body脚本URL, parse_lianli_body, parse_product_page
from .fetcher import HttpFetcher
from .models import SourceConfig
from .repository import IngestionRepository


@dataclass(frozen=True)
class CrawlSummary:
    """单次爬取任务的汇总统计。"""
    run_id: int
    fetched: int      # 发起请求的总次数（含 304）
    updated: int      # 成功解析并写入数据库的数量
    unchanged: int    # 服务器返回 304（内容未变化）的数量
    failed: int       # 发生异常的数量


class CatalogCrawler:
    """按数据源列表顺序执行爬取、解析、入库的完整流程。"""

    def __init__(
        self,
        repository: IngestionRepository,
        fetcher: HttpFetcher | None = None,
    ) -> None:
        self.repository = repository
        self.fetcher = fetcher or HttpFetcher()

    def run(
        self,
        sources: list[SourceConfig],
        exchange_rates: dict[str, float] | None = None,
        dry_run: bool = False,
    ) -> CrawlSummary:
        """
        执行完整爬取任务。
        dry_run=True 时解析页面但不写入数据库，用于测试。
        """
        rates = {"USD": 7.25, **(exchange_rates or {})}
        run_id = self.repository.start_run()
        fetched = updated = unchanged = failed = 0

        for source in sources:
            if not source.enabled:
                continue

            etag, last_modified = self.repository.register_source(source)
            try:
                result = self.fetcher.fetch(
                    _补全User_Agent(source),
                    etag,
                    last_modified,
                )
                fetched += 1

                # 服务器返回 304：内容未变化，记录后跳过解析
                if result.not_modified:
                    unchanged += 1
                    self.repository.record_page(
                        run_id, source, result.status_code, "",
                        result.content_type, "not_modified",
                    )
                    continue

                # 联力网站需要两步：先抓 Shell 页，再抓 Body.js
                if source.adapter == "lianli":
                    observation = self._抓取联力产品(run_id, source, result.body, fetched)
                    fetched += 1
                else:
                    observation = parse_product_page(source, result.body)

                # 按数据源角色写入不同的表
                if source.source_role == "official":
                    self.repository.upsert_official_product(observation, dry_run=dry_run)
                else:
                    self.repository.promote(run_id, observation, rates, dry_run=dry_run)

                updated += 1
                self.repository.record_page(
                    run_id, source, result.status_code,
                    result.body, result.content_type, "parsed",
                )
                self.repository.mark_source_success(
                    source.source_id, result.etag, result.last_modified
                )

            except Exception as exc:
                failed += 1
                error = f"{type(exc).__name__}: {exc}"
                self.repository.record_page(run_id, source, 0, "", "", "failed", error)
                self.repository.mark_source_error(source.source_id, error)

        self.repository.finish_run(run_id, fetched, updated, failed)
        return CrawlSummary(run_id, fetched, updated, unchanged, failed)

    def _抓取联力产品(
        self,
        run_id: int,
        source: SourceConfig,
        shell_html: str,
        fetched: int,
    ):
        """联力两步抓取：从 Shell HTML 中找到 Body.js URL，再抓取并解析。"""
        body_url = 联力Body脚本URL(source.url, shell_html)
        body_source = SourceConfig(
            source_id=f"{source.source_id}:body",
            url=body_url,
            category=source.category,
            brand=source.brand,
            model=source.model,
            product_id=source.product_id,
            currency=source.currency,
            adapter="raw",
            source_role=source.source_role,
            headers=_补全User_Agent(source).headers,
        )
        body_result = self.fetcher.fetch(body_source)
        self.repository.record_page(
            run_id, body_source, body_result.status_code,
            body_result.body, body_result.content_type, "parsed_supporting_asset",
        )
        return parse_lianli_body(source, body_result.body)


def _补全User_Agent(source: SourceConfig) -> SourceConfig:
    """
    联力网站需要 User-Agent 请求头，若数据源配置中未设置则自动补全。
    其他数据源直接原样返回。
    """
    if source.adapter != "lianli":
        return source
    if any(k.casefold() == "user-agent" for k in source.headers):
        return source
    return replace(
        source,
        headers={**source.headers, "User-Agent": "Mozilla/5.0 (compatible; PCBuilderCatalog/1.0)"},
    )
