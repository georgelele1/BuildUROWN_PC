# SPEC-005: Offline Catalog Crawler

## Goal

Update `data/products.db` outside the interactive Agent workflow so product
selection reads structured, recently observed data without spending LLM tokens.

## Flow

1. A scheduled task runs `scripts/update_catalog.py`.
2. The crawler reads an explicit JSON source manifest.
3. HTTP fetching obeys `robots.txt`, per-host delay, timeout, ETag, and
   Last-Modified.
4. Adapters parse public JSON-LD or product meta data.
5. Every run, page, observation, and price is recorded in SQLite.
6. Valid observations are promoted into the existing `products` table.
7. The LangGraph workflow continues to read only the `products` table.

## Commands

Create the active manifest from `data/crawl_sources.example.json`, then run:

```powershell
python scripts/update_catalog.py --config data/crawl_sources.json --dry-run
python scripts/update_catalog.py --config data/crawl_sources.json
```

The command returns a non-zero exit code when any source fails, making it
suitable for Windows Task Scheduler and CI monitoring.

## Source Rules

- Use exact product pages, not search-result pages.
- Prefer manufacturer or authorized retailer pages with Product JSON-LD.
- Lian Li pages use the `lianli` adapter, which follows the public CDN
  `Body.js` asset and extracts the product heading and visible specification
  text.
- Provide explicit `brand` and `model` overrides when page metadata is vague.
- Do not bypass login, CAPTCHA, anti-bot controls, or site access policies.
- Keep disabled or unstable sources in the manifest with `"enabled": false`.

## Data Policy

- A new product needs category, brand, model, and a valid price.
- Missing fields in a later crawl do not erase existing verified specs.
- The catalog price range is calculated from the latest 20 observations.
- Raw pages and parsed observations remain auditable.

## Marketplace Matching

Official specifications and retail prices use separate tables:

```text
official_products
    -> marketplace_candidates
    -> product_mappings
    -> product_prices
    -> products
```

Import candidates obtained from an authorized API, data export, or low-frequency
browser collection:

```powershell
python scripts/manage_marketplace.py import-official data/official_products.json
python scripts/manage_marketplace.py import-candidates data/marketplace_candidates.json
python scripts/manage_marketplace.py match --platform jd
python scripts/manage_marketplace.py review-list --output outputs/review.json
```

Candidates scoring at least 90 are automatically confirmed. Scores from 75 to
89 enter the review queue. Lower scores are rejected. Version, size, color,
pack quantity, and accessory conflicts are hard rejections.

Approve or reject a review item:

```powershell
python scripts/manage_marketplace.py approve OFFICIAL_ID jd SKU
python scripts/manage_marketplace.py reject OFFICIAL_ID jd SKU
```

Apply only confirmed or manually approved prices:

```powershell
python scripts/manage_marketplace.py apply-prices
```

Manual decisions are preserved when matching runs again.
