"""Helpers shared by the RQ scripts: fit + evaluate + save, and result bookkeeping."""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from . import config
from .evaluation import evaluate_model, summarize


def run(model, split, ks=config.KS, verbose=True, targets=None):
    """Fit `model` on split.histories, evaluate, return (per_user_df, summary_dict)."""
    t0 = time.time()
    model.fit(split.histories, split.n_items)
    fit_s = time.time() - t0
    per_user = evaluate_model(model, split, ks, targets=targets, verbose=verbose)
    summary = summarize(per_user, dataset=split.name, mode=split.mode, model=model.name,
                        fit_seconds=round(fit_s, 1), eval_seconds=round(time.time() - t0 - fit_s, 1))
    if verbose:
        k = min(ks)
        print(f"  {model.name:<14} recall@{k}={summary[f'recall@{k}']:.4f}  "
              f"ndcg@{k}={summary[f'ndcg@{k}']:.4f}  rep={summary[f'recall_rep@{k}']:.4f}  "
              f"exp={summary[f'recall_exp@{k}']:.4f}  ({summary['fit_seconds']}s fit)")
    return per_user, summary


def per_user_path(rq: str, dataset: str, model: str) -> Path:
    return config.RESULTS_DIR / rq / "per_user" / f"{dataset}__{model}.csv.gz"


def save_per_user(df: pd.DataFrame, rq: str, dataset: str, model: str):
    path = per_user_path(rq, dataset, model)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def load_per_user(rq: str, dataset: str, model: str) -> pd.DataFrame:
    path = per_user_path(rq, dataset, model)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run the {rq} script first.")
    return pd.read_csv(path)


def update_table(path: Path, rows: list[dict], keys=("dataset", "model")) -> pd.DataFrame:
    """Append rows to a CSV table, replacing earlier rows with the same keys."""
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        old = old[~old.set_index(list(keys)).index.isin(new.set_index(list(keys)).index)]
        new = pd.concat([old, new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False)
    return new
