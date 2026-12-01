"""Shared recommender interface and helpers.

Every model implements

    fit(histories, n_items)          -> self      histories[u] = list of baskets (item arrays)
    score(u, history)                -> np.ndarray of length n_items (higher = better)

and inherits `recommend(u, history, k, mask=None)`, which returns the top-k items.
Items with score <= 0 count as "no evidence"; if a model has evidence for fewer than
k items, the list is filled with globally popular items (a common NBR convention, so
every method returns exactly k items and the metrics stay comparable).
`mask` (boolean, length n_items) restricts the candidates, e.g. to repeat-only or
explore-only items; this is what the hybrid approach uses.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


class Recommender:
    name = "base"

    def fit(self, histories, n_items: int):
        self.n_items = n_items
        counts = np.bincount(np.concatenate([b for h in histories for b in h]), minlength=n_items)
        self.popularity = counts.astype(np.float64)
        self.pop_order = np.argsort(-counts, kind="stable")
        self._fit(histories)
        return self

    def _fit(self, histories):  # overridden by subclasses
        pass

    def score(self, u: int, history) -> np.ndarray:
        raise NotImplementedError

    def recommend(self, u: int, history, k: int, mask: np.ndarray | None = None) -> np.ndarray:
        return top_k(self.score(u, history), k, self.pop_order, mask)

    def __repr__(self):
        params = {k: v for k, v in self.__dict__.items() if isinstance(v, (int, float, str, bool))}
        params.pop("n_items", None)
        return f"{self.name}({', '.join(f'{k}={v}' for k, v in params.items())})"


# --------------------------------------------------------------------------- helpers
def top_k(scores: np.ndarray, k: int, fill_order: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Top-k items by score (> 0), then filled with `fill_order`; respects `mask`."""
    if mask is not None:
        scores = np.where(mask, scores, 0.0)
    pos = np.flatnonzero(scores > 0)
    if len(pos) > k:
        pos = pos[np.argpartition(-scores[pos], k - 1)[:k]]
    ranked = pos[np.argsort(-scores[pos], kind="stable")]
    if len(ranked) >= k:
        return ranked[:k]
    taken = np.zeros(len(scores), bool)
    taken[ranked] = True
    if mask is not None:
        taken |= ~mask
    fill = fill_order[~taken[fill_order]][: k - len(ranked)]
    return np.concatenate([ranked, fill]).astype(np.int64)


def decayed_profile(history, decay: float) -> tuple[np.ndarray, np.ndarray]:
    """Time-decayed item frequency of one user: the most recent basket has weight 1,
    the one before `decay`, then decay^2, ...  Returns (items, weights)."""
    n = len(history)
    items = np.concatenate(history)
    weights = np.concatenate([np.full(len(b), decay ** (n - 1 - i)) for i, b in enumerate(history)])
    uniq, inv = np.unique(items, return_inverse=True)
    return uniq, np.bincount(inv, weights=weights)


def basket_matrix(baskets, n_items: int) -> sp.csr_matrix:
    """Binary (n_baskets x n_items) matrix."""
    indptr = np.r_[0, np.cumsum([len(b) for b in baskets])]
    indices = np.concatenate(baskets) if baskets else np.empty(0, np.int64)
    return sp.csr_matrix((np.ones(len(indices), np.float32), indices, indptr), shape=(len(baskets), n_items))


def topn_cooccurrence(A: sp.csr_matrix, B: sp.csr_matrix, top_n: int, transform=None,
                      exclude_diagonal: bool = False, block: int = 512) -> sp.csr_matrix:
    """Item x item matrix of A^T B, keeping only the top_n entries of every row.

    Computed in row blocks so memory stays bounded. `transform(rows, cols, counts)`
    turns raw co-occurrence counts into the final values (e.g. Jaccard similarity).
    """
    n = A.shape[1]
    At = A.T.tocsr()
    rows_out, cols_out, vals_out = [], [], []
    for start in range(0, n, block):
        M = (At[start:start + block] @ B).tocsr()
        M.sum_duplicates()
        coo = M.tocoo()
        r, c, v = coo.row + start, coo.col, coo.data.astype(np.float64)
        if exclude_diagonal:
            keep = r != c
            r, c, v = r[keep], c[keep], v[keep]
        if transform is not None:
            v = transform(r, c, v)
        keep = v > 0
        r, c, v = r[keep], c[keep], v[keep]
        if len(v) == 0:
            continue
        # top_n per row: sort by (row, -value) and keep the first top_n of each row
        order = np.lexsort((-v, r))
        r, c, v = r[order], c[order], v[order]
        first = np.r_[0, np.flatnonzero(np.diff(r)) + 1]
        rank = np.arange(len(r)) - np.repeat(first, np.diff(np.r_[first, len(r)]))
        keep = rank < top_n
        rows_out.append(r[keep]); cols_out.append(c[keep]); vals_out.append(v[keep])
    if not rows_out:
        return sp.csr_matrix((n, B.shape[1]))
    return sp.csr_matrix((np.concatenate(vals_out), (np.concatenate(rows_out), np.concatenate(cols_out))),
                         shape=(n, B.shape[1]))
