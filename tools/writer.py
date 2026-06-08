"""
Writer — saves build reports to disk and provides list/load utilities.
"""

import os
import re
from datetime import datetime
from pathlib import Path

OUTPUTS_DIR = Path("./outputs")
OUTPUTS_DIR.mkdir(exist_ok=True)


def save_report(content: str, label: str = "build") -> str:
    """Save a report to disk. Returns the file path."""
    safe_label = re.sub(r"[^\w\s-]", "", label)[:40].strip().replace(" ", "_")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{timestamp}_{safe_label}.md"
    path = OUTPUTS_DIR / filename
    path.write_text(content, encoding="utf-8")
    return str(path)


def list_reports() -> list[dict]:
    """Return a list of saved reports, newest first."""
    reports = []
    for f in sorted(OUTPUTS_DIR.glob("*.md"), reverse=True):
        stat = f.stat()
        reports.append({
            "filename": f.name,
            "path": str(f),
            "created": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M"),
            "size_kb": round(stat.st_size / 1024, 1),
        })
    return reports


def load_report(path: str) -> str:
    """Load a report file by path."""
    return Path(path).read_text(encoding="utf-8")
