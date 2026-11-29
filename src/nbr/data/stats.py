"""Descriptive statistics, including the repeat ratio (proposal, Sec. 2 "Data").

Repeat ratio of a basket = share of its items that the user bought in any earlier
basket. The dataset repeat ratio is the mean over all baskets except each user's
first one. We also report the repeat ratio of the test baskets alone, since that is
what the evaluation sees.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .dataset import BasketData


def basket_repeat_ratios(baskets) -> list[float]:
    """Repeat ratio of every basket after the first, for one user."""
    seen: set[int] = set(baskets[0].tolist())
    ratios = []
    for b in baskets[1:]:
        items = b.tolist()
        ratios.append(sum(i in seen for i in items) / len(items))
        seen.update(items)
    return ratios


def dataset_stats(data: BasketData) -> dict:
    sizes = np.array([len(b) for bs in data.baskets for b in bs])
    per_user = np.array([len(bs) for bs in data.baskets])
    all_ratios, test_ratios = [], []
    for bs in data.baskets:
        r = basket_repeat_ratios(bs)
        all_ratios.extend(r)
        test_ratios.append(r[-1])
    n_promo_items = sum(len(p) for ps in data.promo for p in ps)
    n_promo_baskets = sum(len(p) > 0 for ps in data.promo for p in ps)
    return {
        "dataset": data.name,
        "users": data.n_users,
        "items": data.n_items,
        "baskets": int(per_user.sum()),
        "interactions": int(sizes.sum()),
        "avg_basket_size": float(sizes.mean()),
        "avg_baskets_per_user": float(per_user.mean()),
        "median_baskets_per_user": float(np.median(per_user)),
        "repeat_ratio": float(np.mean(all_ratios)),
        "test_repeat_ratio": float(np.mean(test_ratios)),
        "promo_item_share": n_promo_items / sizes.sum(),
        "baskets_with_promo_share": n_promo_baskets / per_user.sum(),
    }


def stats_table(datas) -> pd.DataFrame:
    return pd.DataFrame([dataset_stats(d) for d in datas])
