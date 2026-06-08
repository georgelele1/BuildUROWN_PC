"""
Tool: benchmark_lookup
Agent 3 uses this to retrieve real performance data.
Plain functions — no @tool decorator.
"""

import logging
from database.benchmarks import (
    get_cpu, get_gpu, fps_estimate, performance_score, is_loaded, get_db_stats,
)

logger = logging.getLogger("tools.benchmark_lookup")


def lookup_fps(gpu_benchmark_id: str, resolution: str = "1440p") -> dict:
    """Look up real FPS estimates for a GPU at a given resolution."""
    return fps_estimate(gpu_benchmark_id, resolution)


def lookup_performance_score(
    cpu_benchmark_id: str,
    gpu_benchmark_id: str,
    use_cases: list[str],
) -> int:
    """Compute a 0-100 overall performance score weighted by use case."""
    return performance_score(cpu_benchmark_id, gpu_benchmark_id, use_cases)


def lookup_cpu_benchmark(benchmark_id: str) -> dict:
    """Fetch raw CPU benchmark data by benchmark_id."""
    b = get_cpu(benchmark_id)
    if not b:
        return {}
    return {
        "id": b.id,
        "name": b.name,
        "gaming_score": b.gaming_score,
        "productivity_score": b.productivity_score,
        "multithread_score": b.multithread_score,
        "singlethread_score": b.singlethread_score,
    }


def lookup_gpu_benchmark(benchmark_id: str) -> dict:
    """Fetch raw GPU benchmark data by benchmark_id."""
    b = get_gpu(benchmark_id)
    if not b:
        return {}
    return {
        "id": b.id,
        "name": b.name,
        "fps_1080p_high": b.fps_1080p_high,
        "fps_1440p_high": b.fps_1440p_high,
        "fps_4k_high": b.fps_4k_high,
        "vram_gb": b.vram_gb,
        "rasterization_score": b.rasterization_score,
        "ray_tracing_score": b.ray_tracing_score,
        "ai_ml_score": b.ai_ml_score,
    }


def get_benchmark_status() -> dict:
    """Return a summary of the currently loaded benchmark database."""
    stats = get_db_stats()
    return {
        "loaded": is_loaded(),
        "cpu_benchmarks": stats["cpu_count"],
        "gpu_benchmarks": stats["gpu_count"],
    }