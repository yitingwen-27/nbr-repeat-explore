"""Descriptive statistics and repeat ratio of every processed dataset.

    python scripts/dataset_stats.py            # all datasets that have been preprocessed
Writes results/tables/dataset_stats.csv
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from nbr import config  # noqa: E402
from nbr.data import load_processed  # noqa: E402
from nbr.data.stats import stats_table  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(config.DATASETS))
    args = ap.parse_args()

    datas = [load_processed(d) for d in args.datasets if config.processed_path(d).exists()]
    if not datas:
        sys.exit("No processed datasets found. Run scripts/preprocess.py first.")
    table = stats_table(datas).sort_values("repeat_ratio", ascending=False)
    out = config.RESULTS_DIR / "tables"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "dataset_stats.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.precision", 3):
        print(table.to_string(index=False))
    print(f"\nSaved to {out / 'dataset_stats.csv'}")


if __name__ == "__main__":
    main()
