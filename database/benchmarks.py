"""
Benchmark Database — CSV-driven loader.

Two separate CSV files:
  benchmarks_cpu.csv  — CPU gaming/productivity/cinebench scores
  benchmarks_gpu.csv  — GPU FPS at 1080p/1440p/4K + VRAM + scores

See templates in database/csv_templates/

Runtime flow:
  load_benchmarks_csv(cpu_path, gpu_path)  — parse both files
  is_loaded()                              — check if data is available
  get_cpu(), get_gpu()                     — fetch by benchmark_id
  fps_estimate(), performance_score()      — query helpers for Agent 3
"""

import csv
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

logger = logging.getLogger("database.benchmarks")

DATA_DIR = Path("database/data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

CPU_CSV = DATA_DIR / "benchmarks_cpu.csv"
GPU_CSV = DATA_DIR / "benchmarks_gpu.csv"


# ── Data models ─────────────────────────────────────────────────────────

@dataclass
class CPUBenchmark:
    id: str
    name: str
    gaming_score: int
    productivity_score: int
    multithread_score: int
    singlethread_score: int


@dataclass
class GPUBenchmark:
    id: str
    name: str
    fps_1080p_high: int
    fps_1440p_high: int
    fps_4k_high: int
    vram_gb: int
    rasterization_score: int
    ray_tracing_score: int
    ai_ml_score: int


# ── In-memory stores ─────────────────────────────────────────────────────

CPU_BENCHMARKS: dict[str, CPUBenchmark] = {}
GPU_BENCHMARKS: dict[str, GPUBenchmark] = {}
_cpu_loaded_from: str = ""
_gpu_loaded_from: str = ""
_load_errors: list[str] = []


# ── CSV parsing ──────────────────────────────────────────────────────────

def _int(val: str, default: int = 0) -> int:
    try:
        return int(float(val.strip())) if val.strip() else default
    except (ValueError, AttributeError):
        return default


def load_cpu_csv(path: str | Path) -> tuple[dict[str, CPUBenchmark], list[str]]:
    path = Path(path)
    results: dict[str, CPUBenchmark] = {}
    errors: list[str] = []

    if not path.exists():
        return {}, [f"CPU benchmark file not found: {path}"]

    required = {"id", "name", "gaming_score", "productivity_score",
                "multithread_score", "singlethread_score"}
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                return {}, ["CPU benchmark CSV is empty"]

            headers = {h.strip().lower() for h in reader.fieldnames}
            missing = required - headers
            if missing:
                return {}, [f"CPU benchmark CSV missing columns: {sorted(missing)}"]

            for row_num, row in enumerate(reader, start=2):
                row = {k.strip().lower(): v for k, v in row.items()}
                bid = row.get("id", "").strip()
                if not bid:
                    errors.append(f"CPU row {row_num}: missing id, skipped")
                    continue
                results[bid] = CPUBenchmark(
                    id=bid,
                    name=row.get("name", bid).strip(),
                    gaming_score=_int(row.get("gaming_score", "0")),
                    productivity_score=_int(row.get("productivity_score", "0")),
                    multithread_score=_int(row.get("multithread_score", "0")),
                    singlethread_score=_int(row.get("singlethread_score", "0")),
                )
    except UnicodeDecodeError:
        return {}, ["CPU benchmark file encoding error — save as UTF-8"]
    except Exception as e:
        return {}, [f"Failed to read CPU benchmark CSV: {e}"]

    return results, errors


def load_gpu_csv(path: str | Path) -> tuple[dict[str, GPUBenchmark], list[str]]:
    path = Path(path)
    results: dict[str, GPUBenchmark] = {}
    errors: list[str] = []

    if not path.exists():
        return {}, [f"GPU benchmark file not found: {path}"]

    required = {"id", "name", "fps_1080p_high", "fps_1440p_high", "fps_4k_high",
                "vram_gb", "rasterization_score", "ray_tracing_score", "ai_ml_score"}
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                return {}, ["GPU benchmark CSV is empty"]

            headers = {h.strip().lower() for h in reader.fieldnames}
            missing = required - headers
            if missing:
                return {}, [f"GPU benchmark CSV missing columns: {sorted(missing)}"]

            for row_num, row in enumerate(reader, start=2):
                row = {k.strip().lower(): v for k, v in row.items()}
                bid = row.get("id", "").strip()
                if not bid:
                    errors.append(f"GPU row {row_num}: missing id, skipped")
                    continue
                results[bid] = GPUBenchmark(
                    id=bid,
                    name=row.get("name", bid).strip(),
                    fps_1080p_high=_int(row.get("fps_1080p_high", "0")),
                    fps_1440p_high=_int(row.get("fps_1440p_high", "0")),
                    fps_4k_high=_int(row.get("fps_4k_high", "0")),
                    vram_gb=_int(row.get("vram_gb", "0")),
                    rasterization_score=_int(row.get("rasterization_score", "0")),
                    ray_tracing_score=_int(row.get("ray_tracing_score", "0")),
                    ai_ml_score=_int(row.get("ai_ml_score", "0")),
                )
    except UnicodeDecodeError:
        return {}, ["GPU benchmark file encoding error — save as UTF-8"]
    except Exception as e:
        return {}, [f"Failed to read GPU benchmark CSV: {e}"]

    return results, errors


def load_from_files(
    cpu_path: str | Path = CPU_CSV,
    gpu_path: str | Path = GPU_CSV,
) -> tuple[int, int, list[str]]:
    """
    Load both benchmark CSVs and register them.
    Returns (cpu_count, gpu_count, errors).
    """
    global CPU_BENCHMARKS, GPU_BENCHMARKS, _cpu_loaded_from, _gpu_loaded_from, _load_errors

    all_errors: list[str] = []

    cpu_data, cpu_errors = load_cpu_csv(cpu_path)
    all_errors.extend(cpu_errors)
    CPU_BENCHMARKS = cpu_data
    _cpu_loaded_from = str(cpu_path) if cpu_data else ""

    gpu_data, gpu_errors = load_gpu_csv(gpu_path)
    all_errors.extend(gpu_errors)
    GPU_BENCHMARKS = gpu_data
    _gpu_loaded_from = str(gpu_path) if gpu_data else ""

    _load_errors = all_errors
    logger.info(f"Benchmarks loaded: {len(cpu_data)} CPU, {len(gpu_data)} GPU")
    return len(cpu_data), len(gpu_data), all_errors


def is_loaded() -> bool:
    return bool(CPU_BENCHMARKS or GPU_BENCHMARKS)


def get_db_stats() -> dict:
    return {
        "cpu_count": len(CPU_BENCHMARKS),
        "gpu_count": len(GPU_BENCHMARKS),
        "cpu_loaded_from": _cpu_loaded_from or "not loaded",
        "gpu_loaded_from": _gpu_loaded_from or "not loaded",
        "warnings": _load_errors,
    }


# ── Query helpers ────────────────────────────────────────────────────────

def get_cpu(benchmark_id: str) -> Optional[CPUBenchmark]:
    return CPU_BENCHMARKS.get(benchmark_id)


def get_gpu(benchmark_id: str) -> Optional[GPUBenchmark]:
    return GPU_BENCHMARKS.get(benchmark_id)


def fps_estimate(gpu_benchmark_id: str, resolution: str = "1440p") -> dict:
    b = GPU_BENCHMARKS.get(gpu_benchmark_id)
    if not b:
        return {"1080p": "N/A", "1440p": "N/A", "4K": "N/A"}
    return {
        "1080p": b.fps_1080p_high,
        "1440p": b.fps_1440p_high,
        "4K":    b.fps_4k_high,
    }


def performance_score(
    cpu_benchmark_id: str,
    gpu_benchmark_id: str,
    use_cases: list[str],
) -> int:
    """
    Compute a 0-100 score weighted by use case.
    Falls back to 60 if benchmark data is unavailable.
    """
    cpu = CPU_BENCHMARKS.get(cpu_benchmark_id)
    gpu = GPU_BENCHMARKS.get(gpu_benchmark_id)

    if not cpu and not gpu:
        return 60

    weights = _use_case_weights(use_cases)
    score = 0.0

    if gpu:
        score += weights["gpu_raster"] * gpu.rasterization_score
        score += weights["gpu_rt"]     * gpu.ray_tracing_score
        score += weights["ai_ml"]      * gpu.ai_ml_score
    if cpu:
        score += weights["cpu_gaming"]       * cpu.gaming_score
        score += weights["cpu_productivity"] * cpu.productivity_score

    return min(100, max(1, int(score)))


def _use_case_weights(use_cases: list[str]) -> dict:
    uc = [u.lower() for u in use_cases]
    if "ai/ml" in uc or "machine learning" in uc:
        return {"gpu_raster": 0.15, "gpu_rt": 0.05, "ai_ml": 0.50,
                "cpu_gaming": 0.05, "cpu_productivity": 0.25}
    if "video editing" in uc or "3d/cad" in uc:
        return {"gpu_raster": 0.20, "gpu_rt": 0.10, "ai_ml": 0.20,
                "cpu_gaming": 0.10, "cpu_productivity": 0.40}
    if "gaming" in uc:
        return {"gpu_raster": 0.45, "gpu_rt": 0.20, "ai_ml": 0.05,
                "cpu_gaming": 0.25, "cpu_productivity": 0.05}
    return {"gpu_raster": 0.20, "gpu_rt": 0.05, "ai_ml": 0.10,
            "cpu_gaming": 0.20, "cpu_productivity": 0.45}


# ── Auto-load on import if default files exist ───────────────────────────

if CPU_CSV.exists() or GPU_CSV.exists():
    _c, _g, _e = load_from_files()
    if _e:
        logger.warning(f"Benchmark CSVs loaded with {len(_e)} warning(s)")
else:
    logger.info(
        "No benchmark CSVs found. Upload them via the Database Manager in the UI."
    )