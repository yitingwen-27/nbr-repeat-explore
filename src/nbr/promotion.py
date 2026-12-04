"""RQ3: do promotions distort association rules? (Dunnhumby only)

An item is *promoted* in a basket if any of RETAIL_DISC, COUPON_DISC or
COUPON_MATCH_DISC is non-zero for that line (see data/preprocess.py).

Part A - rule-set comparison.
    Baskets are split into those WITH at least one promoted item and those WITHOUT.
    Rules are mined separately from each group (same relative support/confidence)
    and compared: overlap of the two rule sets and, for shared rules, the shift in
    support, confidence and lift.

Part B - promotion-adjusted lift (a candidate correction).
    A co-occurrence of items i and j in a basket is down-weighted by lam (0..1) when
    i or j was promoted in that basket:
        C_lam(i, j) = C_regular(i, j) + lam * (C_all(i, j) - C_regular(i, j))
        S_lam(i)    = S_regular(i)    + lam * (S_all(i)    - S_regular(i))
    where "regular" counts only non-promoted occurrences. Then
        conf_lam(i -> j) = C_lam(i, j) / S_lam(i)
        lift_lam(i -> j) = conf_lam(i -> j) / (S_lam(j) / n_baskets)
    lam = 1 gives ordinary pair rules (the baseline); lam = 0 ignores every
    promotion-driven co-occurrence. The recommender scores items exactly like
    models.assoc_rules (best matching rule from the recent baskets), restricted to
    one-item antecedents so all lam values are computed the same way.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .models.assoc_rules import apriori, generate_rules
from .models.base import Recommender, basket_matrix


# ------------------------------------------------------------------ Part A
def split_by_promo(histories, history_promo):
    with_promo, without = [], []
    for h, p in zip(histories, history_promo):
        for b, pb in zip(h, p):
            (with_promo if len(pb) else without).append(b)
    return with_promo, without


def mine_rules(baskets, min_support: float, min_confidence: float, max_len: int = 2) -> pd.DataFrame:
    if not baskets:
        return pd.DataFrame(columns=["antecedent", "consequent", "support", "confidence", "lift"])
    min_count = max(2, math.ceil(min_support * len(baskets)))
    return generate_rules(apriori(baskets, min_count, max_len), len(baskets), min_confidence)


def compare_rule_sets(promo_rules: pd.DataFrame, regular_rules: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    a = promo_rules.set_index(["antecedent", "consequent"])
    b = regular_rules.set_index(["antecedent", "consequent"])
    common = a.join(b, how="inner", lsuffix="_promo", rsuffix="_regular")
    union = len(a.index.union(b.index))
    summary = {
        "rules_promo_baskets": len(a),
        "rules_regular_baskets": len(b),
        "rules_shared": len(common),
        "jaccard_overlap": len(common) / union if union else float("nan"),
        "only_in_promo": len(a) - len(common),
        "only_in_regular": len(b) - len(common),
    }
    for m in ("support", "confidence", "lift"):
        if len(common):
            summary[f"mean_{m}_promo"] = float(common[f"{m}_promo"].mean())
            summary[f"mean_{m}_regular"] = float(common[f"{m}_regular"].mean())
            summary[f"median_{m}_ratio_promo_over_regular"] = float(
                (common[f"{m}_promo"] / common[f"{m}_regular"]).median())
    return summary, common.reset_index()


# ------------------------------------------------------------------ Part B
class PromotionAdjustedRules(Recommender):
    def __init__(self, promo_histories, lam: float = 1.0, min_support: float = 0.001,
                 min_confidence: float = 0.05, recent_baskets: int = 3, top_n: int = 200,
                 rank_by: str = "confidence", block: int = 512):
        self.promo_histories = promo_histories
        self.lam, self.min_support, self.min_confidence = lam, min_support, min_confidence
        self.recent_baskets, self.top_n, self.rank_by, self.block = recent_baskets, top_n, rank_by, block
        self.name = f"pair_rules_lam{lam:g}"

    def _fit(self, histories):
        baskets = [b for h in histories for b in h]
        promos = [p for ph in self.promo_histories for p in ph]
        n = len(baskets)
        B = basket_matrix(baskets, self.n_items)
        P = basket_matrix(promos, self.n_items)
        R = (B - P).tocsr()          # regular-price (non-promoted) occurrences
        R.eliminate_zeros()
        lam = self.lam
        s_lam = np.asarray(R.sum(axis=0)).ravel() + lam * np.asarray(P.sum(axis=0)).ravel()
        min_count = max(2, math.ceil(self.min_support * n))

        Bt, Rt = B.T.tocsr(), R.T.tocsr()
        rows, cols, confs, lifts = [], [], [], []
        for start in range(0, self.n_items, self.block):
            M_all = Bt[start:start + self.block] @ B
            M_reg = Rt[start:start + self.block] @ R
            M = (M_reg + lam * (M_all - M_reg)).tocoo()
            r, c, v = M.row + start, M.col, M.data.astype(np.float64)
            keep = (r != c) & (v >= min_count) & (s_lam[r] > 0)
            r, c, v = r[keep], c[keep], v[keep]
            conf = v / s_lam[r]
            keep = conf >= self.min_confidence
            r, c, conf = r[keep], c[keep], conf[keep]
            if len(r) == 0:
                continue
            lift = conf / (s_lam[c] / n)
            key = conf if self.rank_by == "confidence" else lift
            order = np.lexsort((-key, r))
            r, c, conf, lift, key = r[order], c[order], conf[order], lift[order], key[order]
            first = np.r_[0, np.flatnonzero(np.diff(r)) + 1]
            rank = np.arange(len(r)) - np.repeat(first, np.diff(np.r_[first, len(r)]))
            keep = rank < self.top_n
            rows.append(r[keep]); cols.append(c[keep]); confs.append(conf[keep]); lifts.append(lift[keep])

        shape = (self.n_items, self.n_items)
        if rows:
            r, c = np.concatenate(rows), np.concatenate(cols)
            conf, lift = np.concatenate(confs), np.concatenate(lifts)
        else:
            r = c = np.empty(0, np.int64)
            conf = lift = np.empty(0)
        primary, secondary = (conf, lift) if self.rank_by == "confidence" else (lift, conf)
        value = primary + 1e-6 * secondary / (1 + secondary)
        self.value = sp.csr_matrix((value, (r, c)), shape=shape)
        self.rules = pd.DataFrame({"antecedent": r, "consequent": c, "confidence": conf, "lift": lift})
        self.n_rules = len(self.rules)

    def score(self, u, history):
        recent = np.unique(np.concatenate(history[-self.recent_baskets:]))
        return np.asarray(self.value[recent].max(axis=0).todense()).ravel()


def regular_price_targets(split, mode: str = "items"):
    """Targets for Part B evaluation.

    mode="items"   : the non-promoted items of each target basket
    mode="baskets" : only target baskets with no promoted item at all (others empty)
    Users with an empty target are skipped by the evaluator.
    """
    out = []
    for t, p in zip(split.targets, split.target_promo):
        if mode == "items":
            out.append(np.setdiff1d(t, p))
        else:
            out.append(t if len(p) == 0 else np.empty(0, np.int64))
    return out
