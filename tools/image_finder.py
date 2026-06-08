"""
Image Finder — Agent 2 tool.

Best strategy:
1. Use product_url and extract og:image / twitter:image.
2. Search exact product name only if product_url fails.
3. Use category fallback as final fallback.
"""

import re
import logging
from html import unescape
from urllib.parse import urljoin

import httpx

logger = logging.getLogger("tools.image_finder")


CATEGORY_FALLBACKS = {
    "CPU": "https://images.unsplash.com/photo-1591799264318-7e6ef8ddb7ea?w=300&q=70",
    "GPU": "https://images.unsplash.com/photo-1587202372583-49330a15584d?w=300&q=70",
    "Motherboard": "https://images.unsplash.com/photo-1518770660439-4636190af475?w=300&q=70",
    "RAM": "https://images.unsplash.com/photo-1562976540-1502c2145186?w=300&q=70",
    "Storage": "https://images.unsplash.com/photo-1597852074816-d933c7d2b988?w=300&q=70",
    "PSU": "https://images.unsplash.com/photo-1544382631-8a14d41db94a?w=300&q=70",
    "Case": "https://images.unsplash.com/photo-1587202372599-2adcf0e9b9e7?w=300&q=70",
    "Cooling": "https://images.unsplash.com/photo-1587202372634-32705e3bf49c?w=300&q=70",
    "Fans": "https://images.unsplash.com/photo-1587202372775-e229f172b9d7?w=300&q=70",
}


GOOD_IMAGE_DOMAINS = [
    "amd.com",
    "intel.com",
    "nvidia.com",
    "asus.com",
    "msi.com",
    "gigabyte.com",
    "asrock.com",
    "corsair.com",
    "kingston.com",
    "crucial.com",
    "samsung.com",
    "wd.com",
    "westerndigital.com",
    "seagate.com",
    "seasonic.com",
    "evga.com",
    "bequiet.com",
    "coolermaster.com",
    "lian-li.com",
    "nzxt.com",
    "fractal-design.com",
    "neweggimages.com",
    "newegg.com",
    "amazon.com",
    "media-amazon.com",
    "bestbuy.com",
    "bhphotovideo.com",
    "microcenter.com",
    "pcpartpicker.com",
]


BAD_IMAGE_DOMAINS = [
    "youtube.com",
    "youtu.be",
    "reddit.com",
    "facebook.com",
    "instagram.com",
    "pinterest.com",
    "x.com",
    "twitter.com",
    "tiktok.com",
    "tomshardware.com",
    "techpowerup.com",
    "videocardz.com",
    "wccftech.com",
    "pcgamer.com",
    "anandtech.com",
    "guru3d.com",
]


def fetch_product_images(
    products: list[dict],
    search_queries: dict | None = None,
) -> dict:
    """
    Resolve image URLs.

    Args:
        products:
            [
              {
                "id": "...",
                "cat": "GPU",
                "brand": "MSI",
                "name": "...",
                "product_url": "https://..."
              }
            ]

        search_queries:
            optional fallback queries

    Returns:
        {product_id: image_url}
    """

    search_queries = search_queries or {}
    result = {}

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
    }

    with httpx.Client(timeout=10.0, follow_redirects=True, headers=headers) as client:
        for prod in products:
            pid = prod.get("id")
            cat = prod.get("cat", "")
            brand = prod.get("brand", "")
            name = prod.get("name", "")
            product_url = prod.get("product_url") or prod.get("url") or ""

            image_url = None

            # 1. Best source: product page og:image
            if product_url:
                try:
                    image_url = fetch_og_image(client, product_url)
                    if image_url:
                        logger.info(f"Image from product_url for {pid}: {image_url}")
                except Exception as e:
                    logger.debug(f"og:image failed for {pid}: {e}")

            # 2. Fallback: exact product image search
            if not image_url:
                query = search_queries.get(pid) or build_strict_image_query(brand, name)
                try:
                    image_url = _ddg_image_search(client, query)
                    if image_url:
                        logger.info(f"Image from DDG for {pid}: {image_url}")
                except Exception as e:
                    logger.debug(f"DDG image search failed for {pid}: {e}")

            # 3. Final fallback
            if not image_url:
                image_url = CATEGORY_FALLBACKS.get(cat)

            result[pid] = image_url

    return result


def build_strict_image_query(brand: str, name: str) -> str:
    """
    Keep query strict.
    Do not use vague terms like 'best gaming gpu'.
    """

    text = f"{brand} {name}".strip()
    text = re.sub(r"\s+", " ", text)

    # Product page is usually better than random images.
    return f"{text} official product image"


def fetch_og_image(client: httpx.Client, product_url: str) -> str | None:
    """
    Extract og:image or twitter:image from product page.
    """

    if not product_url.startswith("http"):
        return None

    resp = client.get(product_url, timeout=10)
    if resp.status_code >= 400:
        return None

    html = resp.text
    base_url = str(resp.url)

    patterns = [
        r'<meta[^>]+property=["\']og:image["\'][^>]+content=["\']([^"\']+)["\']',
        r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+property=["\']og:image["\']',
        r'<meta[^>]+name=["\']twitter:image["\'][^>]+content=["\']([^"\']+)["\']',
        r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+name=["\']twitter:image["\']',
        r'<meta[^>]+property=["\']og:image:secure_url["\'][^>]+content=["\']([^"\']+)["\']',
        r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+property=["\']og:image:secure_url["\']',
    ]

    for pattern in patterns:
        m = re.search(pattern, html, flags=re.IGNORECASE)
        if not m:
            continue

        url = unescape(m.group(1)).strip()
        if not url:
            continue

        url = urljoin(base_url, url)

        if _looks_like_image_url(url):
            return url

    # Some pages use JSON-LD image field.
    jsonld_match = re.search(
        r'"image"\s*:\s*"(https?://[^"]+)"',
        html,
        flags=re.IGNORECASE,
    )
    if jsonld_match:
        url = unescape(jsonld_match.group(1)).strip()
        if _looks_like_image_url(url):
            return url

    return None


def _ddg_image_search(client: httpx.Client, query: str) -> str | None:
    """
    DuckDuckGo fallback.
    This is intentionally strict and filters bad domains.
    """

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36"
        ),
    }

    resp = client.get(
        "https://duckduckgo.com/",
        params={"q": query, "iax": "images", "ia": "images"},
        headers=headers,
        timeout=8,
    )

    vqd_match = re.search(r'vqd=["\']([^"\']+)["\']', resp.text)
    if not vqd_match:
        return None

    vqd = vqd_match.group(1)

    img_resp = client.get(
        "https://duckduckgo.com/i.js",
        params={"q": query, "vqd": vqd, "f": ",,,,,", "p": "1"},
        headers=headers,
        timeout=8,
    )

    if img_resp.status_code >= 400:
        return None

    data = img_resp.json()
    results = data.get("results", [])

    if not results:
        return None

    candidates = []

    for r in results[:20]:
        url = r.get("image", "")
        title = r.get("title", "")
        source = r.get("url", "")
        w = int(r.get("width", 0) or 0)
        h = int(r.get("height", 0) or 0)

        if not url:
            continue

        if w < 250 or h < 180:
            continue

        if _is_bad_url(url) or _is_bad_url(source):
            continue

        score = 0

        combined = f"{url} {title} {source}".lower()

        for d in GOOD_IMAGE_DOMAINS:
            if d in combined:
                score += 5

        if "product" in combined:
            score += 2
        if "official" in combined:
            score += 2
        if "review" in combined:
            score -= 2
        if "benchmark" in combined:
            score -= 3
        if "youtube" in combined:
            score -= 5

        candidates.append((score, url))

    if not candidates:
        return None

    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def _looks_like_image_url(url: str) -> bool:
    if not url or not url.startswith("http"):
        return False

    lower = url.lower()

    if _is_bad_url(lower):
        return False

    image_hints = [
        ".jpg",
        ".jpeg",
        ".png",
        ".webp",
        ".avif",
        "image",
        "images",
        "media",
        "cdn",
        "product",
    ]

    return any(h in lower for h in image_hints)


def _is_bad_url(url: str) -> bool:
    lower = url.lower()

    return any(bad in lower for bad in BAD_IMAGE_DOMAINS)