"""RQ1: how do classic pattern-mining methods compare across domains with different
repeat-purchase rates?

    python scripts/run_rq1.py                                  # all datasets, all models
    python scripts/run_rq1.py --datasets tafeng --models svd markov

For every dataset x model: fit on histories, evaluate on each user's last basket,
report overall / repeat / explore metrics. Outputs
    results/rq1/summary.csv                 one row per dataset x model
    results/rq1/per_user/<ds>__<model>.csv.gz   per-user scores (for significance tests)
    results/rq1/ranking.csv                 method rank per dataset (by NDCG@10)
    results/rq1/fig_rq1.png                 overall / repeat / explore Recall@10
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from nbr import config  # noqa: E402
from nbr.data import leave_last_split, load_processed  # noqa: E402
from nbr.data.stats import dataset_stats  # noqa: E402
from nbr.experiment import run, save_per_user, update_table  # noqa: E402
from nbr.models.registry import ALL_MODELS, build  # noqa: E402
from nbr.plots import grouped_bars  # noqa: E402

OUT = config.RESULTS_DIR / "rq1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(config.DATASETS), choices=config.DATASETS)
    ap.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS)
    ap.add_argument("--mode", default="test", choices=["val", "test"])
    args = ap.parse_args()

    rows, repeat_ratio = [], {}
    for ds in args.datasets:
        data = load_processed(ds)
        repeat_ratio[ds] = dataset_stats(data)["repeat_ratio"]
        split = leave_last_split(data, args.mode)
        print(f"\n=== {ds}: {data.n_users:,} users, {data.n_items:,} items, "
              f"repeat ratio {repeat_ratio[ds]:.3f} ===")
        for name in args.models:
            model = build(name, ds)
            per_user, summary = run(model, split)
            summary["repeat_ratio"] = repeat_ratio[ds]
            save_per_user(per_user, "rq1", ds, name)
            rows.append(summary)

    summary = update_table(OUT / "summary.csv", rows)
    test = summary[summary["mode"] == "test"] if "test" in set(summary["mode"]) else summary
    ranking = test.assign(rank=test.groupby("dataset")["ndcg@10"].rank(ascending=False, method="min"))
    ranking = ranking.pivot(index="model", columns="dataset", values="rank")
    ranking.to_csv(OUT / "ranking.csv")

    # datasets ordered from most to least repetitive
    order = (test.groupby("dataset")["repeat_ratio"].first().sort_values(ascending=False).index.tolist())
    labels = [f"{d}\n(rep {test.loc[test.dataset == d, 'repeat_ratio'].iloc[0]:.2f})" for d in order]
    tmp = test.copy()
    tmp["dataset"] = tmp["dataset"].map(dict(zip(order, labels)))
    grouped_bars(tmp, ["recall@10", "recall_rep@10", "recall_exp@10"],
                 ["Recall@10 (all items)", "Recall@10 (repeat items)", "Recall@10 (explore items)"],
                 labels, OUT / "fig_rq1.png",
                 models=[m for m in ALL_MODELS if m in set(test["model"])])

    cols = ["dataset", "model", "recall@10", "ndcg@10", "phr@10", "recall_rep@10", "recall_exp@10", "rep_share@10"]
    with pd.option_context("display.width", 200, "display.precision", 4):
        print("\n", test[cols].sort_values(["dataset", "ndcg@10"], ascending=[True, False]).to_string(index=False))
        print("\nRank by NDCG@10 (1 = best):\n", ranking)
    print(f"\nSaved results to {OUT}")


if __name__ == "__main__":
    main()
