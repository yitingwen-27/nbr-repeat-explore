"""Repeat-explore hybrid (RQ2; proposal: "candidate designs include generating repeat
and explore candidates with different methods and merging the two lists with either
a global or a user-specific balance").

This file implements those two CANDIDATE designs so they can be tested; which one
(if any) to keep should follow from the RQ1 results.

* repeat list  : `repeat_model` ranks only items the user has bought before
* explore list : `explore_model` ranks only items the user has never bought
* merge        : position by position, a repeat item is taken whenever fewer than
                 round(alpha * position) of the items so far are repeat items, so
                 every prefix (top-10, top-20, ...) has about an alpha share of repeat
                 items. If one list runs out, the other one fills the rest.

balance = "global": the same alpha for every user (tuned on the validation split).
balance = "user"  : alpha_u = user's historical repeat ratio, shrunk toward the
                    dataset mean for users with short histories:
                    alpha_u = (n_u * r_u + m * r_mean) / (n_u + m)
                    n_u = number of the user's baskets with a repeat ratio,
                    m   = `shrinkage`.
"""
from __future__ import annotations

import numpy as np

from ..data.dataset import history_items
from ..data.stats import basket_repeat_ratios
from .base import Recommender


class RepeatExploreHybrid(Recommender):
    def __init__(self, repeat_model, explore_model, balance: str = "global", alpha: float = 0.5,
                 shrinkage: float = 5.0, fit_submodels: bool = True, cache: dict | None = None):
        if balance not in ("global", "user"):
            raise ValueError("balance must be 'global' or 'user'")
        self.repeat_model, self.explore_model = repeat_model, explore_model
        self.balance, self.alpha, self.shrinkage = balance, alpha, shrinkage
        self.fit_submodels = fit_submodels
        # cache of (repeat_list, explore_list) per user; share it between hybrids that
        # use the same fitted sub-models to make an alpha grid search cheap
        self.cache = {} if cache is None else cache
        self.name = f"hybrid_{balance}"

    def _fit(self, histories):
        if self.fit_submodels:
            self.repeat_model.fit(histories, self.n_items)
            self.explore_model.fit(histories, self.n_items)
            self.cache.clear()
        if self.balance == "user":
            stats = [basket_repeat_ratios(h) if len(h) > 1 else [] for h in histories]
            all_r = np.concatenate([np.asarray(s) for s in stats if s]) if any(stats) else np.array([0.5])
            r_mean = float(all_r.mean())
            self.user_alpha = np.array([(len(s) * np.mean(s) + self.shrinkage * r_mean) / (len(s) + self.shrinkage)
                                        if s else r_mean for s in stats])
            self.mean_alpha = r_mean

    def user_alpha_of(self, u: int) -> float:
        return float(self.user_alpha[u]) if self.balance == "user" else self.alpha

    def _lists(self, u, history, k):
        hit = self.cache.get(u)
        if hit is not None and len(hit[1]) >= k:
            return hit
        seen = history_items(history)
        in_hist = np.zeros(self.n_items, bool)
        in_hist[seen] = True
        rep = self.repeat_model.recommend(u, history, min(k, len(seen)), mask=in_hist)
        exp = self.explore_model.recommend(u, history, k, mask=~in_hist)
        self.cache[u] = (rep, exp)
        return rep, exp

    def recommend(self, u, history, k, mask=None):
        rep, exp = self._lists(u, history, k)
        alpha = self.user_alpha_of(u)
        out, i, j = [], 0, 0
        for pos in range(1, k + 1):
            want_rep = i < round(alpha * pos)
            if (want_rep and i < len(rep)) or j >= len(exp):
                if i >= len(rep):
                    break
                out.append(rep[i]); i += 1
            else:
                out.append(exp[j]); j += 1
        return np.asarray(out, dtype=np.int64)
