"""Truncated SVD of the user-item matrix (Lecture 4).

R[u, i] = log(1 + time-decayed purchase frequency of item i by user u).
R ≈ U_k Σ_k V_k^T with k = n_components; a user's scores are the reconstructed row
U_k[u] Σ_k V_k^T, so items bought by similar users get high scores even if the user
never bought them.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD

from .. import config
from .base import Recommender, decayed_profile


class SVDRecommender(Recommender):
    name = "svd"

    def __init__(self, n_components: int = 64, decay: float = 0.9, seed: int = config.SEED):
        self.n_components, self.decay, self.seed = n_components, decay, seed

    def _fit(self, histories):
        rows, cols, vals = [], [], []
        for u, h in enumerate(histories):
            items, w = decayed_profile(h, self.decay)
            rows.append(np.full(len(items), u)); cols.append(items); vals.append(np.log1p(w))
        R = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(len(histories), self.n_items), dtype=np.float32)
        k = min(self.n_components, min(R.shape) - 1)
        svd = TruncatedSVD(n_components=k, random_state=self.seed)
        self.user_factors = svd.fit_transform(R)       # U Σ
        self.item_factors = svd.components_            # V^T
        self.explained_variance = float(svd.explained_variance_ratio_.sum())

    def score(self, u, history):
        return self.user_factors[u] @ self.item_factors
