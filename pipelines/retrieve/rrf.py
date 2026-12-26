"""Reciprocal rank fusion (Cormack et al., 2009)."""

import math
from collections.abc import Mapping, Sequence


def rrf_fuse(rankings: Mapping[str, Sequence[str]], k: int = 60) -> list[tuple[str, float]]:
    """Sum of 1 / (k + rank) over the lists an id appears in, ranks from 1. Ties break by id."""
    if k < 0:
        raise ValueError("k must not be negative")
    parts: dict[str, list[float]] = {}
    for name, ids in rankings.items():
        if len(set(ids)) != len(ids):
            raise ValueError(f"ranking '{name}' lists an id twice")
        for rank, item in enumerate(ids, start=1):
            parts.setdefault(item, []).append(1 / (k + rank))
    # fsum makes the total independent of the order of the lists.
    scores = {item: math.fsum(values) for item, values in parts.items()}
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
