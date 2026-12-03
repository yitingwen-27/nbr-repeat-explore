"""Grid-search hyper-parameters on the VALIDATION split (second-to-last basket).

    python scripts/tune.py --dataset tafeng
    python scripts/tune.py --dataset hm --models svd markov --max-users 10000

Selection metric: NDCG@10. Writes results/tuning/<dataset>.json; run_rq1/2/3 then
use these values automatically (see config.model_params). The test basket is never
used here.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from nbr import config  # noqa: E402
from nbr.data import leave_last_split, load_processed  # noqa: E402
from nbr.evaluation import evaluate_model, summarize  # noqa: E402
from nbr.models.registry import build  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=config.DATASETS)
    ap.add_argument("--models", nargs="+", default=list(config.TUNING_GRID))
    ap.add_argument("--metric", default="ndcg@10")
    ap.add_argument("--max-users", type=int, default=None,
                    help="evaluate on a random subset of users to save time (models still use all histories)")
    args = ap.parse_args()

    split = leave_last_split(load_processed(args.dataset), "val")
    users = None
    if args.max_users and args.max_users < len(split.histories):
        users = np.random.default_rng(config.SEED).choice(len(split.histories), args.max_users, replace=False)

    out = config.RESULTS_DIR / "tuning" / f"{args.dataset}.json"
    best = json.loads(out.read_text()) if out.exists() else {}
    for name in args.models:
        grid = config.TUNING_GRID[name]
        keys = list(grid)
        results = []
        for values in itertools.product(*(grid[k] for k in keys)):
            params = dict(zip(keys, values))
            model = build(name, args.dataset, **params).fit(split.histories, split.n_items)
            score = summarize(evaluate_model(model, split, users=users, verbose=False))[args.metric]
            results.append((score, params))
            print(f"[{args.dataset}] {name} {params} -> {args.metric}={score:.4f}")
        score, params = max(results, key=lambda r: r[0])
        best[name] = params
        print(f"[{args.dataset}] best {name}: {params} ({args.metric}={score:.4f})\n")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(best, indent=2))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
