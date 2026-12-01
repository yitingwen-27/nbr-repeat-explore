import math

import numpy as np
import pandas as pd

from nbr.evaluation.metrics import ndcg_at_k, phr_at_k, recall_at_k
from nbr.evaluation.significance import paired_test


def test_recall_and_phr():
    rec = np.array([5, 1, 9, 2])
    truth = {1, 2, 3, 4}
    assert recall_at_k(rec, truth, 2) == 0.25
    assert recall_at_k(rec, truth, 4) == 0.5
    assert phr_at_k(rec, truth, 1) == 0.0
    assert phr_at_k(rec, truth, 2) == 1.0
    assert math.isnan(recall_at_k(rec, set(), 4))


def test_ndcg_rewards_rank():
    truth = {1, 2}
    top = ndcg_at_k(np.array([1, 2, 7, 8]), truth, 4)
    bottom = ndcg_at_k(np.array([7, 8, 1, 2]), truth, 4)
    assert top == 1.0
    expected = (1 / math.log2(4) + 1 / math.log2(5)) / (1 + 1 / math.log2(3))
    assert math.isclose(bottom, expected)


def test_paired_test():
    noise = np.random.default_rng(0).normal(0, 0.05, 50)
    a = pd.DataFrame({"user": range(50), "m": np.linspace(0.5, 1, 50) + noise})
    b = pd.DataFrame({"user": range(50), "m": np.linspace(0.0, 0.5, 50)})
    r = paired_test(a, b, "m")
    assert r["n"] == 50 and r["diff"] > 0 and r["t_pvalue"] < 0.001
