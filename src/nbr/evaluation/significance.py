"""Paired significance tests on per-user scores (proposal, Sec. 2 "Evaluation")."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def paired_test(a: pd.DataFrame, b: pd.DataFrame, metric: str) -> dict:
    """Compare method A vs B on `metric` over the users both were evaluated on.

    Reports the mean difference (A - B), a paired t-test and a Wilcoxon signed-rank
    test. Users with NaN in either method (e.g. no explore items) are dropped.
    """
    m = a[["user", metric]].merge(b[["user", metric]], on="user", suffixes=("_a", "_b")).dropna()
    x, y = m[f"{metric}_a"].to_numpy(), m[f"{metric}_b"].to_numpy()
    out = {"metric": metric, "n": len(m), "mean_a": x.mean() if len(m) else np.nan,
           "mean_b": y.mean() if len(m) else np.nan, "diff": (x - y).mean() if len(m) else np.nan}
    if len(m) < 2 or np.allclose(x, y):
        out.update(t_pvalue=np.nan, wilcoxon_pvalue=np.nan)
        return out
    out["t_pvalue"] = float(stats.ttest_rel(x, y).pvalue)
    try:
        out["wilcoxon_pvalue"] = float(stats.wilcoxon(x, y).pvalue)
    except ValueError:
        out["wilcoxon_pvalue"] = np.nan
    return out
