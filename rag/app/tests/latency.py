"""Mesure et résumé de latences (en secondes) pour les tests."""

import math
import time
from contextlib import contextmanager


@contextmanager
def timer(samples: list[float]):
    """Ajoute à `samples` la durée (perf_counter) du bloc."""
    start = time.perf_counter()
    try:
        yield
    finally:
        samples.append(time.perf_counter() - start)


def percentile(samples: list[float], pct: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


def summarize(samples: list[float]) -> dict[str, float]:
    if not samples:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    return {
        "count": len(samples),
        "mean": sum(samples) / len(samples),
        "p50": percentile(samples, 50),
        "p95": percentile(samples, 95),
        "max": max(samples),
    }


def format_summary(label: str, samples: list[float]) -> str:
    s = summarize(samples)
    return (
        f"{label}: n={s['count']} mean={s['mean'] * 1000:.1f}ms "
        f"p50={s['p50'] * 1000:.1f}ms p95={s['p95'] * 1000:.1f}ms max={s['max'] * 1000:.1f}ms"
    )
