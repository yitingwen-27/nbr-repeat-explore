"""Top-K metrics for one user (binary relevance).

rec    : ranked list of recommended items
truth  : set of items in the target basket

Recall@K = |hits in top K| / |truth|
NDCG@K   = DCG@K / IDCG@K,  DCG = sum over hits of 1 / log2(rank + 1),
           IDCG = best possible DCG = sum_{r=1}^{min(|truth|, K)} 1 / log2(r + 1)
PHR@K    = 1 if at least one hit in top K else 0  (personal hit ratio)
"""
from __future__ import annotations

import numpy as np

_DISCOUNT = 1.0 / np.log2(np.arange(2, 1002))  # rank 1 -> 1/log2(2)


def hits(rec, truth: set) -> np.ndarray:
    return np.fromiter((i in truth for i in rec), dtype=bool, count=len(rec))


def recall_at_k(rec, truth: set, k: int) -> float:
    if not truth:
        return float("nan")
    return hits(rec[:k], truth).sum() / len(truth)


def ndcg_at_k(rec, truth: set, k: int) -> float:
    if not truth:
        return float("nan")
    h = hits(rec[:k], truth)
    dcg = _DISCOUNT[: len(h)][h].sum()
    idcg = _DISCOUNT[: min(len(truth), k)].sum()
    return dcg / idcg


def phr_at_k(rec, truth: set, k: int) -> float:
    if not truth:
        return float("nan")
    return float(hits(rec[:k], truth).any())
