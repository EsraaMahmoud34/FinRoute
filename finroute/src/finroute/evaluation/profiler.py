"""Latency, RAM, and GPU profiling utilities for FinRoute retrieval evaluation."""

from __future__ import annotations

import os
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass


def _current_rss_mb() -> float:
    try:
        import psutil

        return float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 * 1024.0)
    except Exception:
        return 0.0


def _cuda_stats() -> tuple[bool, float]:
    try:
        import torch

        if torch.cuda.is_available():
            vram_mb = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
            return True, vram_mb
    except Exception:
        pass
    return False, 0.0


@dataclass
class QueryProfile:
    """Measured execution cost for a single retrieval call."""

    latency_ms: float = 0.0
    rss_mb: float = 0.0
    vram_mb: float = 0.0
    gpu_sec: float = 0.0


@contextmanager
def profile_query() -> Iterator[QueryProfile]:
    """Context manager measuring wall-clock latency, RSS memory, and CUDA usage."""
    prof = QueryProfile()
    has_cuda, _ = _cuda_stats()
    if has_cuda:
        try:
            import torch

            torch.cuda.synchronize()
        except Exception:
            has_cuda = False

    start = time.perf_counter()
    try:
        yield prof
    finally:
        if has_cuda:
            try:
                import torch

                torch.cuda.synchronize()
            except Exception:
                pass
        elapsed_s = max(0.0, time.perf_counter() - start)
        prof.latency_ms = elapsed_s * 1000.0
        prof.rss_mb = _current_rss_mb()
        _, prof.vram_mb = _cuda_stats()
        prof.gpu_sec = elapsed_s if has_cuda else 0.0


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile (0..100) for a non-empty sequence."""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def summarize_profiles(profiles: Sequence[QueryProfile]) -> dict[str, float]:
    """Aggregate latency and memory statistics across QueryProfile records."""
    if not profiles:
        return {
            "mean_latency_ms": 0.0,
            "p50_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "min_latency_ms": 0.0,
            "max_latency_ms": 0.0,
            "total_gpu_sec": 0.0,
            "peak_rss_mb": 0.0,
            "peak_vram_mb": 0.0,
        }
    latencies = [p.latency_ms for p in profiles]
    return {
        "mean_latency_ms": sum(latencies) / len(latencies),
        "p50_latency_ms": percentile(latencies, 50.0),
        "p95_latency_ms": percentile(latencies, 95.0),
        "min_latency_ms": min(latencies),
        "max_latency_ms": max(latencies),
        "total_gpu_sec": sum(p.gpu_sec for p in profiles),
        "peak_rss_mb": max(p.rss_mb for p in profiles),
        "peak_vram_mb": max(p.vram_mb for p in profiles),
    }
