"""Remove repeat detections of the same pattern.

The same X, A, B, C pivots can be re-evaluated when D is replaced by a more
extreme pivot; keep only the first (earliest-confirmed) detection. The old
implementation deduplicated on D price alone, which deleted unrelated patterns
years apart that happened to share a round price.
"""
from __future__ import annotations


def remove_duplicates(patterns: list[dict]) -> list[dict]:
    seen: set[tuple] = set()
    unique = []
    for p in sorted(patterns, key=lambda p: p["confirmed_index"]):
        key = (p["pattern"], p["direction"], tuple(p["pivot_indices"][:4]))
        if key in seen:
            continue
        seen.add(key)
        unique.append(p)
    return unique
