"""
Product Database — CSV-driven loader.

No hardcoded products. Users upload their own CSV files via the
Database Manager page in the Streamlit UI (or place them in
database/data/ manually).

CSV format: see database/csv_templates/products_template.csv

Runtime flow:
  1. load_products_csv(path)  — parse a CSV file into ProductSpec list
  2. register(specs)          — load into the in-memory PRODUCT_DB dict
  3. get_candidates(...)      — query for agent use (same API as before)
  4. get_db_stats()           — summary for the UI dashboard

Multi-value fields (use_cases, form_factors_supported) use | as separator:
  Gaming|Streaming|Video Editing
"""

import csv
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger("database.products")

# Default data directory — created on first run
DATA_DIR = Path("database/data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

PRODUCTS_CSV = DATA_DIR / "products.csv"
TEMPLATE_CSV = Path("database/csv_templates/products_template.csv")

# Required columns — everything else is optional
REQUIRED_COLUMNS = {"id", "brand", "name", "price", "category", "specs"}

# Valid categories
VALID_CATEGORIES = {
    "CPU", "GPU", "Motherboard", "RAM", "Storage",
    "PSU", "Case", "Cooling", "Fans",
}


# ── Data model ──────────────────────────────────────────────────────────

@dataclass
class ProductSpec:
    id: str
    brand: str
    name: str
    price: int
    category: str
    specs: str
    socket: str = ""
    ram_type: str = ""
    wattage: int = 0
    tdp: int = 0
    length_mm: int = 0
    height_mm: int = 0
    max_gpu_length_mm: int = 0
    max_cooler_height_mm: int = 0
    form_factor: str = ""
    form_factors_supported: list[str] = field(default_factory=list)
    use_cases: list[str] = field(default_factory=list)
    tier: str = "Mid-range"
    benchmark_id: str = ""
    available: bool = True

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "brand": self.brand,
            "name": self.name,
            "price": self.price,
            "specs": self.specs,
            "socket": self.socket,
            "ram_type": self.ram_type,
            "wattage": self.wattage,
            "tdp": self.tdp,
            "length_mm": self.length_mm,
            "height_mm": self.height_mm,
            "max_gpu_length_mm": self.max_gpu_length_mm,
            "max_cooler_height_mm": self.max_cooler_height_mm,
            "form_factor": self.form_factor,
            "form_factors_supported": self.form_factors_supported,
            "category": self.category,
            "tier": self.tier,
            "benchmark_id": self.benchmark_id,
            "score": 8.0,
            "recommended": False,
        }


# ── In-memory store ─────────────────────────────────────────────────────

PRODUCT_DB: dict[str, list[ProductSpec]] = {}   # { category: [ProductSpec, ...] }
_load_errors: list[str] = []
_loaded_from: str = ""


# ── CSV parsing ─────────────────────────────────────────────────────────

def _parse_int(val: str, default: int = 0) -> int:
    try:
        return int(float(val.strip())) if val.strip() else default
    except (ValueError, AttributeError):
        return default


def _parse_bool(val: str, default: bool = True) -> bool:
    return val.strip().lower() not in ("false", "0", "no", "n") if val.strip() else default


def _parse_list(val: str) -> list[str]:
    """Split pipe-separated values: 'Gaming|Streaming' -> ['Gaming', 'Streaming']"""
    if not val or not val.strip():
        return []
    return [v.strip() for v in val.split("|") if v.strip()]


def _validate_row(row: dict, row_num: int) -> list[str]:
    """Return list of validation error strings for a row."""
    errors = []
    for col in REQUIRED_COLUMNS:
        if not row.get(col, "").strip():
            errors.append(f"Row {row_num}: missing required column '{col}'")

    if row.get("category", "").strip() not in VALID_CATEGORIES:
        errors.append(
            f"Row {row_num}: invalid category '{row.get('category','')}' "
            f"— must be one of {sorted(VALID_CATEGORIES)}"
        )

    try:
        price = int(float(row.get("price", "0")))
        if price < 0:
            errors.append(f"Row {row_num}: price cannot be negative")
    except ValueError:
        errors.append(f"Row {row_num}: price '{row.get('price','')}' is not a number")

    return errors


def load_products_csv(path: str | Path) -> tuple[list[ProductSpec], list[str]]:
    """
    Parse a products CSV file.

    Returns:
        (products_list, errors_list)
        errors_list is empty on full success; non-empty rows are skipped.
    """
    path = Path(path)
    products: list[ProductSpec] = []
    errors: list[str] = []

    if not path.exists():
        return [], [f"File not found: {path}"]

    try:
        with open(path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)

            # Check required columns exist in header
            if reader.fieldnames is None:
                return [], ["CSV file appears to be empty"]

            headers = {h.strip().lower() for h in reader.fieldnames}
            missing_headers = REQUIRED_COLUMNS - headers
            if missing_headers:
                return [], [
                    f"CSV is missing required columns: {sorted(missing_headers)}. "
                    f"Download the template for the correct format."
                ]

            for row_num, row in enumerate(reader, start=2):
                # Normalise keys to lowercase and strip whitespace
                row = {k.strip().lower(): v for k, v in row.items()}

                row_errors = _validate_row(row, row_num)
                if row_errors:
                    errors.extend(row_errors)
                    continue   # skip invalid rows, don't abort

                try:
                    spec = ProductSpec(
                        id=row["id"].strip(),
                        brand=row["brand"].strip(),
                        name=row["name"].strip(),
                        price=_parse_int(row["price"]),
                        category=row["category"].strip(),
                        specs=row.get("specs", "").strip(),
                        socket=row.get("socket", "").strip(),
                        ram_type=row.get("ram_type", "").strip().upper(),
                        wattage=_parse_int(row.get("wattage", "0")),
                        tdp=_parse_int(row.get("tdp", "0")),
                        length_mm=_parse_int(row.get("length_mm", "0")),
                        height_mm=_parse_int(row.get("height_mm", "0")),
                        max_gpu_length_mm=_parse_int(row.get("max_gpu_length_mm", "0")),
                        max_cooler_height_mm=_parse_int(row.get("max_cooler_height_mm", "0")),
                        form_factor=row.get("form_factor", "").strip(),
                        form_factors_supported=_parse_list(row.get("form_factors_supported", "")),
                        use_cases=_parse_list(row.get("use_cases", "")),
                        tier=row.get("tier", "Mid-range").strip() or "Mid-range",
                        benchmark_id=row.get("benchmark_id", "").strip(),
                        available=_parse_bool(row.get("available", "true")),
                    )
                    products.append(spec)
                except Exception as e:
                    errors.append(f"Row {row_num}: parse error — {e}")

    except UnicodeDecodeError:
        return [], ["File encoding error — please save your CSV as UTF-8"]
    except Exception as e:
        return [], [f"Failed to read CSV: {e}"]

    return products, errors


def register(products: list[ProductSpec]):
    """Load a list of ProductSpec objects into the in-memory PRODUCT_DB."""
    global PRODUCT_DB
    PRODUCT_DB = {}
    for p in products:
        if p.available:
            PRODUCT_DB.setdefault(p.category, []).append(p)
    logger.info(
        f"Registered {len(products)} products across "
        f"{len(PRODUCT_DB)} categories"
    )


def load_from_file(path: str | Path) -> tuple[int, list[str]]:
    """
    Load products from a CSV file and register them.
    Returns (count_loaded, errors).
    Called at startup and when the user uploads a new file.
    """
    global _load_errors, _loaded_from
    products, errors = load_products_csv(path)
    if products:
        register(products)
        _load_errors = errors   # non-fatal warnings
        _loaded_from = str(path)
        logger.info(f"Loaded {len(products)} products from {path}")
    else:
        _load_errors = errors
    return len(products), errors


def is_loaded() -> bool:
    """True if at least one category has products."""
    return bool(PRODUCT_DB)


def get_db_stats() -> dict:
    """Summary for the database manager UI."""
    total = sum(len(v) for v in PRODUCT_DB.values())
    return {
        "total_products": total,
        "categories": {cat: len(prods) for cat, prods in PRODUCT_DB.items()},
        "loaded_from": _loaded_from or "not loaded",
        "warnings": _load_errors,
    }


# ── Query helpers ────────────────────────────────────────────────────────

def search(
    category: str,
    max_price: int = 99999,
    min_price: int = 0,
    use_case: Optional[str] = None,
    tier: Optional[str] = None,
    keyword: str = "",
    limit: int = 10,
) -> list[ProductSpec]:
    results = []
    for p in PRODUCT_DB.get(category, []):
        if not (min_price <= p.price <= max_price):
            continue
        if use_case and use_case not in p.use_cases and "General" not in p.use_cases:
            continue
        if tier and p.tier != tier:
            continue
        if keyword:
            kw = keyword.lower()
            if kw not in p.name.lower() and kw not in p.brand.lower() and kw not in p.specs.lower():
                continue
        results.append(p)
    return sorted(results, key=lambda x: x.price)[:limit]


def get(product_id: str) -> Optional[ProductSpec]:
    for prods in PRODUCT_DB.values():
        for p in prods:
            if p.id == product_id:
                return p
    return None


def get_candidates(
    category: str,
    budget_share: int,
    use_cases: list[str],
    n: int = 3,
) -> list[dict]:
    """
    Return n candidate products for a category within budget_share.
    Returns empty list if DB is not loaded — Agent 1 falls back to LLM.
    """
    if not is_loaded():
        return []

    results = []
    seen_ids: set[str] = set()
    for uc in use_cases:
        for p in search(category, max_price=budget_share, use_case=uc, limit=10):
            if p.id not in seen_ids:
                results.append(p)
                seen_ids.add(p.id)

    if not results:
        results = search(category, max_price=budget_share, limit=10)

    results = sorted(results, key=lambda x: x.price, reverse=True)[:n]
    if not results:
        return []

    out = [p.to_dict() for p in results]
    if out:
        out[0]["recommended"] = True
    return out


# ── Auto-load on import if default file exists ───────────────────────────

if PRODUCTS_CSV.exists():
    count, errs = load_from_file(PRODUCTS_CSV)
    if errs:
        logger.warning(f"Products CSV loaded with {len(errs)} warning(s)")
else:
    logger.info(
        f"No products CSV found at {PRODUCTS_CSV}. "
        "Upload one via the Database Manager in the UI."
    )