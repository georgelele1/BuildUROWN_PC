"""
agent/ingestion/fetcher.py
礼貌性 HTTP 抓取模块。

特性：
  - 遵守 robots.txt（被拒绝时抛出 PermissionError）
  - 按域名限速（同一域名请求间隔 ≥ delay_seconds）
  - 支持 ETag / If-Modified-Since 缓存验证
  - 响应体超限时抛出异常，避免内存溢出
"""

from __future__ import annotations

import time
import urllib.error
import urllib.request
import urllib.robotparser
from dataclasses import dataclass, field
from urllib.parse import urlparse

from .models import FetchResult, SourceConfig


DEFAULT_USER_AGENT = "PCBuilderCatalogBot/1.0 (+offline catalog updater)"


@dataclass
class HttpFetcher:
    """礼貌性 HTTP 抓取器，自动限速并遵守 robots.txt。"""
    delay_seconds: float = 1.0          # 同一域名的最短请求间隔（秒）
    timeout_seconds: float = 20.0       # 单次请求超时（秒）
    max_body_bytes: int = 2_000_000     # 响应体最大字节数（超出则报错）
    user_agent: str = DEFAULT_USER_AGENT

    # 内部状态（不需要外部传入）
    _上次请求时间: dict[str, float] = field(default_factory=dict)
    _robots缓存: dict[str, urllib.robotparser.RobotFileParser] = field(default_factory=dict)

    def fetch(
        self,
        source: SourceConfig,
        etag: str = "",
        last_modified: str = "",
    ) -> FetchResult:
        """
        抓取指定数据源的页面。
        - 被 robots.txt 拒绝时抛出 PermissionError
        - 服务器返回 304 时返回 not_modified=True 的结果
        """
        if not self._robots允许(source.url):
            raise PermissionError(f"robots.txt 禁止抓取：{source.url}")

        self._按域名限速(source.url)

        请求头 = {
            "User-Agent": self.user_agent,
            "Accept": "text/html,application/xhtml+xml",
            **source.headers,
        }
        if etag:
            请求头["If-None-Match"] = etag
        if last_modified:
            请求头["If-Modified-Since"] = last_modified

        request = urllib.request.Request(source.url, headers=请求头)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as resp:
                raw = resp.read(self.max_body_bytes + 1)
                if len(raw) > self.max_body_bytes:
                    raise ValueError(f"响应体超过 {self.max_body_bytes} 字节限制")
                charset = resp.headers.get_content_charset() or "utf-8"
                return FetchResult(
                    url=resp.geturl(),
                    status_code=resp.status,
                    body=raw.decode(charset, errors="replace"),
                    content_type=resp.headers.get("Content-Type", ""),
                    etag=resp.headers.get("ETag", ""),
                    last_modified=resp.headers.get("Last-Modified", ""),
                )
        except urllib.error.HTTPError as exc:
            if exc.code == 304:
                # 内容未变化，无需重新解析
                return FetchResult(
                    url=source.url,
                    status_code=304,
                    body="",
                    content_type="",
                    etag=etag,
                    last_modified=last_modified,
                    not_modified=True,
                )
            raise

    def _robots允许(self, url: str) -> bool:
        """检查 robots.txt 是否允许抓取该 URL；网络异常时返回 False（保守策略）。"""
        parsed = urlparse(url)
        root = f"{parsed.scheme}://{parsed.netloc}"
        robot = self._robots缓存.get(root)
        if robot is None:
            robot = urllib.robotparser.RobotFileParser()
            robot.set_url(f"{root}/robots.txt")
            try:
                robot.read()
            except (OSError, urllib.error.URLError):
                return False
            self._robots缓存[root] = robot
        return robot.can_fetch(self.user_agent, url)

    def _按域名限速(self, url: str) -> None:
        """若距同一域名上次请求未超过 delay_seconds，则等待剩余时间。"""
        host = urlparse(url).netloc
        已过时间 = time.monotonic() - self._上次请求时间.get(host, 0)
        if 已过时间 < self.delay_seconds:
            time.sleep(self.delay_seconds - 已过时间)
        self._上次请求时间[host] = time.monotonic()
