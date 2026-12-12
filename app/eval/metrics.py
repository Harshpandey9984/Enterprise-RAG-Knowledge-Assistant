from __future__ import annotations

import math


def compute_hit_at_k(ranked_filenames: list[str], expected_filename: str, k: int) -> float:
    return 1.0 if expected_filename in ranked_filenames[:k] else 0.0


def compute_reciprocal_rank(ranked_filenames: list[str], expected_filename: str) -> float:
    for idx, fname in enumerate(ranked_filenames, start=1):
        if fname == expected_filename:
            return 1.0 / idx
    return 0.0


def percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile (0 <= pct <= 100)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight
