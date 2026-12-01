"""Baselines (proposal, Sec. 2 "Methods"):

1. GlobalPopularity     - the items bought in the most baskets overall.
2. PersonalTopFrequency - the items the user bought most often, with time decay
                          (recent baskets count more). Recommends repeat items only.
"""
from __future__ import annotations

import numpy as np

from .base import Recommender, decayed_profile


class GlobalPopularity(Recommender):
    name = "global_pop"

    def score(self, u, history):
        return self.popularity


class PersonalTopFrequency(Recommender):
    name = "personal_freq"

    def __init__(self, decay: float = 0.9):
        self.decay = decay

    def score(self, u, history):
        s = np.zeros(self.n_items)
        items, w = decayed_profile(history, self.decay)
        # tiny popularity term breaks ties between equally frequent items
        s[items] = w + 1e-6 * self.popularity[items] / (self.popularity.max() + 1)
        return s
