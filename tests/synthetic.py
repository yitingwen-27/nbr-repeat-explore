"""Small synthetic raw files in the exact formats of the three real datasets.

Used only by the tests, so the whole pipeline can be checked without the real data.
Each synthetic user has favourite items (repeat purchases) and the catalogue has
item "bundles" that tend to be bought together (signal for rules / similarity).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def simulate(n_users=120, n_items=80, n_baskets=(4, 9), basket_size=(2, 7), p_repeat=0.6, seed=0):
    rng = np.random.default_rng(seed)
    bundles = rng.permutation(n_items).reshape(-1, 4)  # groups of 4 co-purchased items
    pop = rng.zipf(1.6, n_items).astype(float)
    pop /= pop.sum()
    rows = []
    for u in range(n_users):
        favourites = rng.choice(n_items, size=5, replace=False, p=pop)
        day = int(rng.integers(0, 10))
        for b in range(int(rng.integers(*n_baskets))):
            day += int(rng.integers(1, 8))
            items = set()
            for _ in range(int(rng.integers(*basket_size))):
                if rng.random() < p_repeat:
                    i = int(rng.choice(favourites))
                else:
                    i = int(rng.choice(n_items, p=pop))
                items.add(i)
                if rng.random() < 0.5:  # add a bundle partner
                    bundle = bundles[np.argwhere(bundles == i)[0][0]]
                    items.add(int(rng.choice(bundle)))
            for i in items:
                rows.append((u, b, day, i, rng.random() < 0.3))
    return pd.DataFrame(rows, columns=["user", "basket", "day", "item", "promo"])


def write_dunnhumby(raw_dir: Path, seed=0):
    df = simulate(seed=seed)
    raw_dir.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame({
        "household_key": df["user"] + 1,
        "BASKET_ID": df["user"] * 1000 + df["basket"] + 26984851472,
        "DAY": df["day"] + 1,
        "PRODUCT_ID": df["item"] + 25671,
        "QUANTITY": 1,
        "SALES_VALUE": 1.99,
        "STORE_ID": 364,
        "RETAIL_DISC": np.where(df["promo"], -0.5, 0.0),
        "TRANS_TIME": 1631,
        "WEEK_NO": df["day"] // 7 + 1,
        "COUPON_DISC": 0.0,
        "COUPON_MATCH_DISC": 0.0,
    })
    out.to_csv(raw_dir / "transaction_data.csv", index=False)
    prod = pd.DataFrame({"PRODUCT_ID": np.arange(80) + 25671, "MANUFACTURER": 1,
                         "DEPARTMENT": "GROCERY", "BRAND": "National",
                         "COMMODITY_DESC": [f"COMMODITY_{i % 20}" for i in range(80)],
                         "SUB_COMMODITY_DESC": "X", "CURR_SIZE_OF_PRODUCT": ""})
    prod.to_csv(raw_dir / "product.csv", index=False)


def write_tafeng(raw_dir: Path, seed=1):
    df = simulate(seed=seed)
    raw_dir.mkdir(parents=True, exist_ok=True)
    dates = pd.Timestamp("2000-11-01") + pd.to_timedelta(df["day"], unit="D")
    out = pd.DataFrame({
        "TRANSACTION_DT": [f"{d.month}/{d.day}/{d.year}" for d in dates],
        "CUSTOMER_ID": df["user"] + 1104905,
        "AGE_GROUP": "35-39",
        "PIN_CODE": "115",
        "PRODUCT_SUBCLASS": "110411",
        "PRODUCT_ID": df["item"] + 4710199010372,
        "AMOUNT": 1,
        "ASSET": 24,
        "SALES_PRICE": 30,
    })
    out.to_csv(raw_dir / "ta_feng_all_months_merged.csv", index=False)


def write_hm(raw_dir: Path, seed=2):
    df = simulate(seed=seed, p_repeat=0.1)
    raw_dir.mkdir(parents=True, exist_ok=True)
    dates = pd.Timestamp("2018-09-20") + pd.to_timedelta(df["day"], unit="D")
    out = pd.DataFrame({
        "t_dat": dates.dt.strftime("%Y-%m-%d"),
        "customer_id": [f"{u:064x}" for u in df["user"] * 7919 + 13],
        "article_id": [f"{i + 108775015:010d}" for i in df["item"]],
        "price": 0.05,
        "sales_channel_id": 2,
    })
    out.to_csv(raw_dir / "transactions_train.csv", index=False)
