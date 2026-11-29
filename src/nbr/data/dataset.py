"""In-memory basket data and the chronological leave-last-out split.

Split (proposal, Sec. 2 "Evaluation"): for every user, the last basket is the test
target, the second-to-last basket is the validation target, and everything before
is history.

    mode="val"  : history = baskets[:-2], target = baskets[-2]   (tuning)
    mode="test" : history = baskets[:-1], target = baskets[-1]   (final numbers)

Models are always fit on the histories of the chosen mode only, so the target
basket of a user is never seen during training.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config

Basket = np.ndarray  # sorted unique item ids


@dataclass
class BasketData:
    name: str
    n_users: int
    n_items: int
    baskets: list[list[Basket]]          # baskets[u][b] -> item ids
    promo: list[list[Basket]]            # promo[u][b]   -> promoted item ids (may be empty)


@dataclass
class Split:
    name: str
    mode: str
    n_items: int
    histories: list[list[Basket]]        # per user, chronological
    targets: list[Basket]                # per user, the basket to predict
    history_promo: list[list[Basket]]
    target_promo: list[Basket]


def from_frame(df: pd.DataFrame, name: str = "data") -> BasketData:
    """Build BasketData from a processed frame (columns user, basket, item, promo)."""
    df = df.sort_values(["user", "basket", "item"], kind="mergesort")
    users = df["user"].to_numpy()
    bkeys = users.astype(np.int64) * 1_000_000 + df["basket"].to_numpy()
    items = df["item"].to_numpy(np.int64)
    promo = df["promo"].to_numpy().astype(bool) if "promo" in df else np.zeros(len(df), bool)

    n_users = int(users.max()) + 1
    n_items = int(items.max()) + 1
    cuts = np.flatnonzero(np.diff(bkeys)) + 1
    starts = np.r_[0, cuts]
    basket_items = np.split(items, cuts)
    basket_promo = [it[p] for it, p in zip(basket_items, np.split(promo, cuts))]
    basket_user = users[starts]

    baskets: list[list[Basket]] = [[] for _ in range(n_users)]
    promos: list[list[Basket]] = [[] for _ in range(n_users)]
    for u, b, p in zip(basket_user, basket_items, basket_promo):
        baskets[u].append(b)
        promos[u].append(p)
    return BasketData(name, n_users, n_items, baskets, promos)


def load_processed(dataset: str, path: Path | None = None) -> BasketData:
    path = Path(path or config.processed_path(dataset))
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python scripts/preprocess.py --dataset {dataset}")
    return from_frame(pd.read_csv(path), name=dataset)


def leave_last_split(data: BasketData, mode: str = "test") -> Split:
    if mode not in ("val", "test"):
        raise ValueError("mode must be 'val' or 'test'")
    cut = 1 if mode == "test" else 2
    hist, targ, hprom, tprom = [], [], [], []
    for bs, ps in zip(data.baskets, data.promo):
        if len(bs) < cut + 1:
            raise ValueError("Every user needs at least 3 baskets; re-run preprocessing.")
        end = len(bs) - cut
        hist.append(bs[:end])
        targ.append(bs[end])
        hprom.append(ps[:end])
        tprom.append(ps[end])
    return Split(data.name, mode, data.n_items, hist, targ, hprom, tprom)


def history_items(history: list[Basket]) -> np.ndarray:
    """All distinct items a user bought in their history."""
    return np.unique(np.concatenate(history)) if history else np.empty(0, np.int64)
