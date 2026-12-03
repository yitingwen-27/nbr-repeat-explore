"""First-order Markov chain over consecutive baskets (Lecture 5; cf. Rendle et al. 2010).

Transition probability from item i in basket t to item j in basket t+1:
    P(j | i) = #(consecutive basket pairs with i in the first and j in the second)
               / #(baskets containing i that have a next basket)
estimated from all users' histories (only the `top_n` largest transitions per item
are kept). A user's score for item j is the average of P(j | i) over the items i in
their most recent basket.
"""
from __future__ import annotations

import numpy as np

from .base import Recommender, basket_matrix, topn_cooccurrence


class MarkovChain(Recommender):
    name = "markov"

    def __init__(self, top_n: int = 200):
        self.top_n = top_n

    def _fit(self, histories):
        prev = [b for h in histories for b in h[:-1]]
        nxt = [b for h in histories for b in h[1:]]
        X = basket_matrix(prev, self.n_items)
        Y = basket_matrix(nxt, self.n_items)
        n_from = np.asarray(X.sum(axis=0)).ravel()

        def transform(r, c, counts):
            return counts / n_from[r]

        self.trans = topn_cooccurrence(X, Y, self.top_n, transform)

    def score(self, u, history):
        last = history[-1]
        return np.asarray(self.trans[last].mean(axis=0)).ravel()
