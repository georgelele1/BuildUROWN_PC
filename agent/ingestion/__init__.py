"""离线产品目录爬取与入库模块。"""

from .crawler import CatalogCrawler, CrawlSummary
from .matcher import OfficialProduct, match_candidate, rank_candidates
from .models import (
    MarketplaceCandidate,
    MatchDecision,
    ProductObservation,
    SourceConfig,
)
from .repository import IngestionRepository

__all__ = [
    "CatalogCrawler",
    "CrawlSummary",
    "IngestionRepository",
    "MarketplaceCandidate",
    "MatchDecision",
    "OfficialProduct",
    "ProductObservation",
    "SourceConfig",
    "match_candidate",
    "rank_candidates",
]
