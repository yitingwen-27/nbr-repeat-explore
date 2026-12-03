"""Item-based similarity recommender (Lectures 3-4).

Two items are similar if they are bought in the same baskets:
    Jaccard(i, j) = |B_i ∩ B_j| / |B_i ∪ B_j|
    cosine(i, j)  = |B_i ∩ B_j| / sqrt(|B_i| |B_j|)
where B_i is the set of baskets containing item i. Only the `top_n` most similar
neighbours of each item are kept. A user's score for item j is
    score(j) = sum_i  w_u(i) * sim(i, j)
with w_u the user's time-decayed purchase frequency.
"""
from __future__ import annotations

import numpy as np

from .base import Recommender, basket_matrix, decayed_profile, topn_cooccurrence


class ItemSimilarity(Recommender):
    def __init__(self, metric: str = "cosine", top_n: int = 100, decay: float = 0.9):
        if metric not in ("cosine", "jaccard"):
            raise ValueError("metric must be 'cosine' or 'jaccard'")
        self.metric, self.top_n, self.decay = metric, top_n, decay
        self.name = f"item_{metric}"

    def _fit(self, histories):
        B = basket_matrix([b for h in histories for b in h], self.n_items)
        n = np.asarray(B.sum(axis=0)).ravel()   # baskets per item

        if self.metric == "jaccard":
            def transform(r, c, inter):
                return inter / (n[r] + n[c] - inter)
        else:
            def transform(r, c, inter):
                return inter / np.sqrt(n[r] * n[c])

        self.sim = topn_cooccurrence(B, B, self.top_n, transform, exclude_diagonal=True)

    def score(self, u, history):
        items, w = decayed_profile(history, self.decay)
        rows = self.sim[items]
        return np.asarray(rows.T @ w).ravel()
