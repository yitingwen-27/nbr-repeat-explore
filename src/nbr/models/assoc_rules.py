"""Association-rule recommender (Lecture 3, Agrawal & Srikant 1994).

1. Mine frequent itemsets with Apriori: level-wise candidate generation
   (join + subset pruning) with support counted on vertical tid-lists.
2. Generate rules X -> y (single-item consequent) with confidence >= min_confidence.
3. For a user, take the items of their `recent_baskets` most recent baskets; every
   rule whose antecedent X is contained in them votes for its consequent y.
   An item's score is its best matching rule, ranked by confidence (ties broken by
   lift) or by lift (ties broken by confidence).
"""
from __future__ import annotations

import math
import warnings
from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd

from .base import Recommender, basket_matrix


def apriori(baskets, min_support_count: int, max_len: int = 3, max_candidates: int = 500_000) -> dict:
    """Frequent itemsets. Returns {sorted item tuple: support count}."""
    n_items = int(max(b.max() for b in baskets if len(b))) + 1
    counts = np.bincount(np.concatenate(baskets), minlength=n_items)
    frequent1 = np.flatnonzero(counts >= min_support_count)
    support = {(int(i),): int(counts[i]) for i in frequent1}
    if max_len < 2 or len(frequent1) < 2:
        return support

    # tid-lists: for every frequent item, the sorted ids of the baskets containing it
    B = basket_matrix(baskets, n_items).tocsc()
    tids = {int(i): B.indices[B.indptr[i]:B.indptr[i + 1]] for i in frequent1}

    # level 2: count all pairs of frequent items at once with a sparse product
    sub = B[:, frequent1]
    co = (sub.T @ sub).tocoo()
    keep = (co.row < co.col) & (co.data >= min_support_count)
    level = {}
    for r, c, v in zip(co.row[keep], co.col[keep], co.data[keep]):
        key = (int(frequent1[r]), int(frequent1[c]))
        support[key] = int(v)
        level[key] = np.intersect1d(tids[key[0]], tids[key[1]], assume_unique=True)

    # levels k >= 3: classic Apriori join + prune, counted by tid-list intersection
    for k in range(3, max_len + 1):
        by_prefix = defaultdict(list)
        for itemset in level:
            by_prefix[itemset[:-1]].append(itemset[-1])
        prev = set(level)
        candidates = []
        for prefix, lasts in by_prefix.items():
            lasts.sort()
            for a, b in combinations(lasts, 2):
                cand = prefix + (a, b)
                if all(s in prev for s in combinations(cand, k - 1)):
                    candidates.append(cand)
        if len(candidates) > max_candidates:
            warnings.warn(f"Apriori: {len(candidates):,} candidates at level {k}; stopping. "
                          "Raise min_support or lower max_len.")
            break
        new_level = {}
        for cand in candidates:
            t = np.intersect1d(level[cand[:-1]], tids[cand[-1]], assume_unique=True)
            if len(t) >= min_support_count:
                support[cand] = len(t)
                new_level[cand] = t
        if not new_level:
            break
        level = new_level
    return support


def generate_rules(support: dict, n_baskets: int, min_confidence: float) -> pd.DataFrame:
    """Rules X -> y from frequent itemsets, with support, confidence and lift."""
    rows = []
    for itemset, s in support.items():
        if len(itemset) < 2:
            continue
        for y in itemset:
            x = tuple(i for i in itemset if i != y)
            conf = s / support[x]
            if conf >= min_confidence:
                lift = conf / (support[(y,)] / n_baskets)
                rows.append((x, y, s / n_baskets, conf, lift))
    return pd.DataFrame(rows, columns=["antecedent", "consequent", "support", "confidence", "lift"])


class AssociationRules(Recommender):
    name = "assoc_rules"

    def __init__(self, min_support=0.001, min_confidence=0.05, max_len=3, recent_baskets=3,
                 rank_by="confidence"):
        if rank_by not in ("confidence", "lift"):
            raise ValueError("rank_by must be 'confidence' or 'lift'")
        self.min_support, self.min_confidence = min_support, min_confidence
        self.max_len, self.recent_baskets, self.rank_by = max_len, recent_baskets, rank_by

    def _fit(self, histories):
        baskets = [b for h in histories for b in h]
        self.n_baskets = len(baskets)
        min_count = max(2, math.ceil(self.min_support * self.n_baskets))
        support = apriori(baskets, min_count, self.max_len)
        self.rules = generate_rules(support, self.n_baskets, self.min_confidence)
        self.n_rules = len(self.rules)
        # index rules by antecedent; value = (consequents, rule score)
        primary, secondary = (("confidence", "lift") if self.rank_by == "confidence"
                              else ("lift", "confidence"))
        sec = self.rules[secondary].to_numpy()
        value = self.rules[primary].to_numpy() + 1e-6 * sec / (1 + sec)
        groups = defaultdict(list)
        for i, ante in enumerate(self.rules["antecedent"].tolist()):
            groups[ante].append(i)
        cons = self.rules["consequent"].to_numpy(np.int64)
        self.index = {ante: (cons[idx], value[idx]) for ante, idx in groups.items()}
        self.ante_sizes = sorted({len(a) for a in self.index})

    def score(self, u, history):
        s = np.zeros(self.n_items)
        recent = np.unique(np.concatenate(history[-self.recent_baskets:])).tolist()
        for size in self.ante_sizes:
            if math.comb(len(recent), size) <= len(self.index):
                antes = combinations(recent, size)          # recent is sorted -> sorted tuples
            else:
                rs = set(recent)
                antes = (a for a in self.index if len(a) == size and rs.issuperset(a))
            for ante in antes:
                hit = self.index.get(ante)
                if hit is not None:
                    np.maximum.at(s, hit[0], hit[1])
        return s
