"""Ranking metrics for questions with one relevant page, and bootstrap intervals."""

import math
from collections.abc import Sequence
from typing import TypedDict

import numpy as np


class Interval(TypedDict):
    mean: float
    low: float
    high: float


def rank_of(ranked: Sequence[str], relevant: str) -> int | None:
    return ranked.index(relevant) + 1 if relevant in ranked else None


def ndcg_at(rank: int | None, k: int) -> float:
    """With one relevant page the ideal gain is 1, so nDCG is the discount at its rank."""
    return 1 / math.log2(rank + 1) if rank is not None and rank <= k else 0.0


def recall_at(rank: int | None, k: int) -> float:
    return 1.0 if rank is not None and rank <= k else 0.0


def reciprocal_rank_at(rank: int | None, k: int) -> float:
    return 1 / rank if rank is not None and rank <= k else 0.0


def bootstrap(values: Sequence[float], *, samples: int = 2000, seed: int = 0) -> Interval:
    """Mean with a 95% percentile interval, resampling questions."""
    data = np.asarray(values, dtype=float)
    if data.size == 0:
        raise ValueError("no values to summarise")
    rng = np.random.default_rng(seed)
    means = [data[rng.integers(0, data.size, data.size)].mean() for _ in range(samples)]
    low, high = np.percentile(means, [2.5, 97.5])
    return {"mean": float(data.mean()), "low": float(low), "high": float(high)}
