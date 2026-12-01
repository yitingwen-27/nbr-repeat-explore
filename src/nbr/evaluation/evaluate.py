"""Evaluate a fitted recommender on a Split.

Following Li et al. (2023), every target basket is also split into
    repeat items  - items the user bought somewhere in their history
    explore items - items new to the user
and Recall / NDCG / PHR are computed against each part separately
(users whose target has no repeat items get NaN for the *_rep metrics, and the
same for *_exp). `rep_share@K` is the share of the recommended items that are
repeat items, which shows how much each method leans on the user's own history.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .. import config
from ..data.dataset import Split, history_items
from .metrics import ndcg_at_k, phr_at_k, recall_at_k

METRICS = {"recall": recall_at_k, "ndcg": ndcg_at_k, "phr": phr_at_k}


def evaluate_model(model, split: Split, ks=config.KS, users=None, targets=None,
                   verbose: bool = True) -> pd.DataFrame:
    """Per-user scores. `targets` optionally overrides split.targets (used in RQ3)."""
    targets = split.targets if targets is None else targets
    users = range(len(split.histories)) if users is None else users
    kmax = max(ks)
    rows = []
    t0 = time.time()
    for n, u in enumerate(users):
        hist = split.histories[u]
        truth = set(targets[u].tolist())
        if not truth:
            continue
        past = set(history_items(hist).tolist())
        rep, exp = truth & past, truth - past
        rec = model.recommend(u, hist, kmax)
        row = {"user": u, "n_truth": len(truth), "n_rep": len(rep), "n_exp": len(exp)}
        for k in ks:
            for mname, fn in METRICS.items():
                row[f"{mname}@{k}"] = fn(rec, truth, k)
                row[f"{mname}_rep@{k}"] = fn(rec, rep, k)
                row[f"{mname}_exp@{k}"] = fn(rec, exp, k)
            row[f"rep_share@{k}"] = np.mean([i in past for i in rec[:k]])
        rows.append(row)
        if verbose and (n + 1) % 5000 == 0:
            print(f"    {n + 1:,} users evaluated ({time.time() - t0:.0f}s)")
    return pd.DataFrame(rows)


def summarize(per_user: pd.DataFrame, **labels) -> dict:
    """Mean of every metric over users (NaNs skipped) plus user counts."""
    out = dict(labels)
    out["n_users"] = len(per_user)
    out["n_users_rep"] = int((per_user["n_rep"] > 0).sum())
    out["n_users_exp"] = int((per_user["n_exp"] > 0).sum())
    for col in per_user.columns:
        if "@" in col:
            out[col] = float(per_user[col].mean(skipna=True))
    return out
