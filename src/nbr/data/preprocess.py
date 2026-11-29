"""Convert each raw dataset into one common basket format.

Common format (one row per user-basket-item), saved as data/processed/<dataset>.csv.gz:

    user    int   0..n_users-1
    basket  int   chronological index of the basket within the user (0 = oldest)
    t       int   day of the basket (days since the first day in the dataset)
    item    int   0..n_items-1
    promo   int   1 if this item was bought on promotion in this basket (Dunnhumby only)

Basket definition (proposal, Sec. 2): Dunnhumby has explicit BASKET_IDs; for Ta Feng
and H&M a basket is all items one customer bought on one day.
Filtering: items in fewer than `min_item_baskets` baskets and users with fewer than
`min_user_baskets` baskets are removed (repeated until stable).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .. import config


# --------------------------------------------------------------------------- helpers
def _upper_columns(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [str(c).strip().upper() for c in df.columns]
    return df


def _find_column(columns, candidates, what):
    for c in candidates:
        if c in columns:
            return c
    raise KeyError(f"Could not find the {what} column. Tried {candidates}; file has {list(columns)}")


def _parse_dates(s: pd.Series) -> pd.Series:
    """Parse dates such as '11/1/2000' or '2000-11-01 00:00:00'."""
    for fmt in ("%m/%d/%Y", "%Y-%m-%d", "%Y-%m-%d %H:%M:%S"):
        parsed = pd.to_datetime(s, format=fmt, errors="coerce")
        if parsed.notna().mean() > 0.95:
            return parsed
    return pd.to_datetime(s, errors="coerce")


def finalize(df: pd.DataFrame, min_item_baskets: int, min_user_baskets: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deduplicate, filter, order baskets and integer-encode users/items.

    `df` needs columns: user, basket_key, t, order, item, promo.
    Returns (processed_df, item_map) where item_map maps item code -> raw item id.
    """
    df = (df.groupby(["user", "basket_key", "item"], as_index=False, sort=False)
            .agg(t=("t", "min"), order=("order", "min"), promo=("promo", "max")))

    for _ in range(10):  # iterate: removing items can push users below the threshold
        n_before = len(df)
        item_cnt = df.groupby("item")["basket_key"].transform("size")
        df = df[item_cnt >= min_item_baskets]
        user_cnt = df.groupby("user")["basket_key"].transform("nunique")
        df = df[user_cnt >= min_user_baskets]
        if len(df) == n_before:
            break

    baskets = (df.groupby(["user", "basket_key"], as_index=False, sort=False)
                 .agg(t=("t", "min"), order=("order", "min"))
                 .sort_values(["user", "t", "order", "basket_key"], kind="mergesort"))
    baskets["basket"] = baskets.groupby("user").cumcount()
    df = df.drop(columns=["t", "order"]).merge(baskets, on=["user", "basket_key"])

    user_codes, _ = pd.factorize(df["user"], sort=True)
    item_codes, item_uniques = pd.factorize(df["item"], sort=True)
    out = pd.DataFrame({
        "user": user_codes.astype(np.int64),
        "basket": df["basket"].to_numpy(np.int64),
        "t": (df["t"] - df["t"].min()).to_numpy(np.int64),
        "item": item_codes.astype(np.int64),
        "promo": df["promo"].astype(np.int8).to_numpy(),
    }).sort_values(["user", "basket", "item"], kind="mergesort").reset_index(drop=True)
    item_map = pd.DataFrame({"item": np.arange(len(item_uniques)), "raw_item": item_uniques})
    return out, item_map


# --------------------------------------------------------------------------- loaders
def load_dunnhumby(raw_dir: Path, item_level: str = "product") -> pd.DataFrame:
    """Dunnhumby The Complete Journey: transaction_data.csv (+ product.csv for commodities)."""
    wanted = {"HOUSEHOLD_KEY", "BASKET_ID", "DAY", "PRODUCT_ID", "TRANS_TIME",
              "RETAIL_DISC", "COUPON_DISC", "COUPON_MATCH_DISC"}
    df = pd.read_csv(raw_dir / "transaction_data.csv", usecols=lambda c: c.strip().upper() in wanted)
    df = _upper_columns(df)
    disc = [c for c in ("RETAIL_DISC", "COUPON_DISC", "COUPON_MATCH_DISC") if c in df.columns]
    promo = (df[disc].fillna(0) != 0).any(axis=1) if disc else pd.Series(False, index=df.index)

    item = df["PRODUCT_ID"]
    if item_level == "commodity":
        prod = _upper_columns(pd.read_csv(raw_dir / "product.csv"))
        mapping = prod.set_index("PRODUCT_ID")["COMMODITY_DESC"]
        item = df["PRODUCT_ID"].map(mapping).fillna("UNKNOWN")
    elif item_level != "product":
        raise ValueError("item_level must be 'product' or 'commodity'")

    return pd.DataFrame({
        "user": df["HOUSEHOLD_KEY"].to_numpy(),
        "basket_key": df["BASKET_ID"].to_numpy(),
        "t": df["DAY"].to_numpy(np.int64),
        "order": df["TRANS_TIME"].to_numpy(np.int64) if "TRANS_TIME" in df else 0,
        "item": item.to_numpy(),
        "promo": promo.to_numpy(),
    })


def load_tafeng(raw_dir: Path) -> pd.DataFrame:
    """Ta Feng grocery (Kaggle 'ta_feng_all_months_merged.csv' or any single CSV)."""
    files = sorted(raw_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No .csv file found in {raw_dir}")
    preferred = [f for f in files if "ta_feng" in f.name.lower()]
    df = _upper_columns(pd.read_csv((preferred or files)[0], dtype=str))
    date_col = _find_column(df.columns, ["TRANSACTION_DT", "TRANSACTION_DATE", "DATE"], "date")
    user_col = _find_column(df.columns, ["CUSTOMER_ID", "CUSTOMER"], "customer")
    item_col = _find_column(df.columns, ["PRODUCT_ID", "PRODUCT"], "product")

    dates = _parse_dates(df[date_col].str.strip())
    keep = dates.notna()
    day = ((dates[keep] - dates[keep].min()).dt.days).to_numpy(np.int64)
    return pd.DataFrame({
        "user": df.loc[keep, user_col].str.strip().to_numpy(),
        "basket_key": day,  # one basket per customer per day
        "t": day,
        "order": 0,
        "item": df.loc[keep, item_col].str.strip().to_numpy(),
        "promo": False,
    })


def load_hm(raw_dir: Path, sample_users: int | None, min_user_baskets: int,
            seed: int = config.SEED, chunksize: int = 2_000_000) -> pd.DataFrame:
    """H&M transactions_train.csv, read in chunks (31M rows).

    Pass 1 counts baskets (customer-days) per customer; customers with at least
    `min_user_baskets` baskets are eligible and `sample_users` of them are drawn at
    random. Pass 2 keeps the full purchase history of the sampled customers.
    """
    path = raw_dir / "transactions_train.csv"
    cols = ["t_dat", "customer_id", "article_id"]
    origin = pd.Timestamp("2018-09-20")

    def read_chunks():
        return pd.read_csv(path, usecols=cols, dtype={"customer_id": str, "article_id": str},
                           chunksize=chunksize)

    def to_keys(chunk):
        key = pd.util.hash_pandas_object(chunk["customer_id"], index=False).to_numpy()
        day = (pd.to_datetime(chunk["t_dat"], format="%Y-%m-%d") - origin).dt.days.to_numpy(np.int64)
        return key, day

    # pass 1: number of distinct days per customer
    pairs = []
    for chunk in read_chunks():
        key, day = to_keys(chunk)
        pairs.append(pd.DataFrame({"key": key, "day": day}).drop_duplicates())
    pairs = pd.concat(pairs, ignore_index=True).drop_duplicates()
    n_days = pairs.groupby("key").size()
    eligible = n_days.index[n_days >= min_user_baskets].to_numpy()
    print(f"[hm] {len(n_days):,} customers, {len(eligible):,} with >= {min_user_baskets} baskets")
    if sample_users and sample_users < len(eligible):
        rng = np.random.default_rng(seed)
        eligible = rng.choice(eligible, size=sample_users, replace=False)
    print(f"[hm] keeping {len(eligible):,} customers")
    del pairs, n_days

    # pass 2: full histories of the sampled customers
    parts = []
    for chunk in read_chunks():
        key, day = to_keys(chunk)
        mask = np.isin(key, eligible)
        if mask.any():
            parts.append(pd.DataFrame({"user": key[mask], "basket_key": day[mask], "t": day[mask],
                                       "order": 0, "item": chunk["article_id"].to_numpy()[mask],
                                       "promo": False}))
    return pd.concat(parts, ignore_index=True)


# --------------------------------------------------------------------------- entry point
def preprocess(dataset: str, raw_dir: Path | None = None, out_dir: Path | None = None,
               item_level: str = "product", sample_users: int | None = None) -> pd.DataFrame:
    """Run preprocessing for one dataset and write <out_dir>/<dataset>.csv.gz."""
    raw_dir = Path(raw_dir or config.RAW_DIR / dataset)
    out_dir = Path(out_dir or config.PROCESSED_DIR)
    p = dict(config.PREPROCESS[dataset])
    if sample_users is not None:
        p["sample_users"] = sample_users

    if dataset == "dunnhumby":
        raw = load_dunnhumby(raw_dir, item_level=item_level)
    elif dataset == "tafeng":
        raw = load_tafeng(raw_dir)
    elif dataset == "hm":
        raw = load_hm(raw_dir, p.get("sample_users"), p["min_user_baskets"])
    else:
        raise ValueError(f"Unknown dataset {dataset!r}; choose from {config.DATASETS}")

    df, item_map = finalize(raw, p["min_item_baskets"], p["min_user_baskets"])
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{dataset}.csv.gz", index=False)
    item_map.to_csv(out_dir / f"{dataset}_items.csv.gz", index=False)
    print(f"[{dataset}] {df['user'].nunique():,} users, {df['item'].nunique():,} items, "
          f"{df.groupby(['user', 'basket']).ngroups:,} baskets, {len(df):,} rows -> {out_dir}")
    return df
