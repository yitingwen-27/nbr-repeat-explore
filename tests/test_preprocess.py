import numpy as np
import pandas as pd

from nbr.data.dataset import leave_last_split
from nbr.data.preprocess import finalize
from nbr.data.stats import basket_repeat_ratios, dataset_stats


def test_all_datasets_load(processed):
    for name, data in processed.items():
        assert data.n_users > 0 and data.n_items > 0, name
        assert all(len(bs) >= 3 for bs in data.baskets), name
        for bs in data.baskets:
            for b in bs:
                assert len(b) == len(np.unique(b))


def test_hm_sampling(processed):
    assert processed["hm"].n_users <= 100


def test_dunnhumby_has_promotions(processed):
    assert dataset_stats(processed["dunnhumby"])["promo_item_share"] > 0
    assert dataset_stats(processed["tafeng"])["promo_item_share"] == 0


def test_split_is_chronological(processed):
    data = processed["tafeng"]
    test = leave_last_split(data, "test")
    val = leave_last_split(data, "val")
    for u in range(data.n_users):
        assert np.array_equal(test.targets[u], data.baskets[u][-1])
        assert np.array_equal(val.targets[u], data.baskets[u][-2])
        assert len(test.histories[u]) == len(data.baskets[u]) - 1
        assert len(val.histories[u]) == len(data.baskets[u]) - 2


def test_finalize_orders_and_filters():
    raw = pd.DataFrame({
        "user": ["a"] * 6 + ["b"] * 2,
        "basket_key": [3, 3, 1, 1, 2, 2, 9, 9],
        "t": [30, 30, 10, 10, 20, 20, 5, 5],
        "order": 0,
        "item": ["x", "y", "x", "z", "x", "y", "x", "y"],
        "promo": False,
    })
    df, items = finalize(raw, min_item_baskets=1, min_user_baskets=3)
    assert df["user"].nunique() == 1           # user b has only one basket
    first = df[df["basket"] == 0]["item"].map(items.set_index("item")["raw_item"])
    assert set(first) == {"x", "z"}            # basket at t=10 comes first


def test_repeat_ratio():
    baskets = [np.array([1, 2]), np.array([1, 3]), np.array([2, 3, 4, 5])]
    assert basket_repeat_ratios(baskets) == [0.5, 0.5]
