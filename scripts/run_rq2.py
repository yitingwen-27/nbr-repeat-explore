"""RQ2: can separating repeat and explore items beat any single method?

Run run_rq1.py first: this script reads results/rq1/summary.csv to choose
    repeat model  = best single method on repeat items  (Recall_rep@10)
    explore model = best single method on explore items (Recall_exp@10)
    reference     = best single method overall          (NDCG@10)
(override with --repeat-model / --explore-model).

    python scripts/run_rq2.py
    python scripts/run_rq2.py --datasets hm --explore-model item_cosine

Steps per dataset
  1. validation split: tune alpha (global balance) and the shrinkage m (user balance)
  2. test split: evaluate both hybrids, paired significance tests vs the reference
Outputs in results/rq2/: summary.csv, significance.csv, val_alpha_curve.csv,
fig_alpha_<dataset>.png, per_user/
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from nbr import config  # noqa: E402
from nbr.data import leave_last_split, load_processed  # noqa: E402
from nbr.evaluation import evaluate_model, summarize  # noqa: E402
from nbr.evaluation.significance import paired_test  # noqa: E402
from nbr.experiment import load_per_user, save_per_user, update_table  # noqa: E402
from nbr.models.hybrid import RepeatExploreHybrid  # noqa: E402
from nbr.models.registry import ALL_MODELS, build  # noqa: E402
from nbr.plots import line_plot  # noqa: E402

OUT = config.RESULTS_DIR / "rq2"
ALPHAS = np.round(np.linspace(0, 1, 11), 2)
SHRINKAGE = [0.0, 1.0, 5.0, 20.0]
SELECT = "ndcg@10"


def choose_models(ds, args):
    path = config.RESULTS_DIR / "rq1" / "summary.csv"
    if not path.exists():
        sys.exit("results/rq1/summary.csv not found: run scripts/run_rq1.py first.")
    s = pd.read_csv(path)
    s = s[(s.dataset == ds) & (s["mode"] == "test")]
    if s.empty:
        sys.exit(f"No RQ1 test results for {ds}: run scripts/run_rq1.py --datasets {ds}")
    rep = args.repeat_model or s.loc[s["recall_rep@10"].idxmax(), "model"]
    # global_pop ignores the user and personal_freq only scores past items, so on explore
    # items both reduce to popularity; they are not real explore models
    candidates = s[~s.model.isin(["global_pop", "personal_freq"])]
    exp = args.explore_model or candidates.loc[candidates["recall_exp@10"].idxmax(), "model"]
    ref = s.loc[s[SELECT].idxmax(), "model"]
    return rep, exp, ref


def fit_pair(rep_name, exp_name, ds, split):
    rep = build(rep_name, ds).fit(split.histories, split.n_items)
    exp = rep if exp_name == rep_name else build(exp_name, ds).fit(split.histories, split.n_items)
    return rep, exp


def hybrid(rep, exp, split, cache, **kw):
    h = RepeatExploreHybrid(rep, exp, fit_submodels=False, cache=cache, **kw)
    return h.fit(split.histories, split.n_items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(config.DATASETS), choices=config.DATASETS)
    ap.add_argument("--repeat-model", choices=ALL_MODELS)
    ap.add_argument("--explore-model", choices=ALL_MODELS)
    args = ap.parse_args()

    summaries, tests, curves = [], [], []
    for ds in args.datasets:
        rep_name, exp_name, ref_name = choose_models(ds, args)
        print(f"\n=== {ds}: repeat={rep_name}, explore={exp_name}, reference={ref_name} ===")
        data = load_processed(ds)

        # ---- 1. tune on validation
        val = leave_last_split(data, "val")
        rep, exp = fit_pair(rep_name, exp_name, ds, val)
        cache = {}
        g_scores = []
        for a in ALPHAS:
            s = summarize(evaluate_model(hybrid(rep, exp, val, cache, balance="global", alpha=a), val, verbose=False))
            g_scores.append(s[SELECT])
            curves.append({"dataset": ds, "balance": "global", "param": a, SELECT: s[SELECT]})
            print(f"  val global alpha={a:.1f}: {SELECT}={s[SELECT]:.4f}")
        best_alpha = float(ALPHAS[int(np.argmax(g_scores))])
        u_scores = []
        for m in SHRINKAGE:
            s = summarize(evaluate_model(hybrid(rep, exp, val, cache, balance="user", shrinkage=m), val, verbose=False))
            u_scores.append(s[SELECT])
            curves.append({"dataset": ds, "balance": "user", "param": m, SELECT: s[SELECT]})
            print(f"  val user shrinkage={m:g}: {SELECT}={s[SELECT]:.4f}")
        best_m = SHRINKAGE[int(np.argmax(u_scores))]
        line_plot(ALPHAS, {"hybrid_global": g_scores}, "alpha (share of repeat items)", "NDCG@10 (validation)",
                  f"{ds}: repeat-explore balance", OUT / f"fig_alpha_{ds}.png")

        # ---- 2. evaluate on test
        test = leave_last_split(data, "test")
        rep, exp = fit_pair(rep_name, exp_name, ds, test)
        cache = {}
        ref_scores = load_per_user("rq1", ds, ref_name)
        for model, param in ((hybrid(rep, exp, test, cache, balance="global", alpha=best_alpha), best_alpha),
                             (hybrid(rep, exp, test, cache, balance="user", shrinkage=best_m), best_m)):
            per_user = evaluate_model(model, test, verbose=False)
            save_per_user(per_user, "rq2", ds, model.name)
            s = summarize(per_user, dataset=ds, model=model.name, repeat_model=rep_name,
                          explore_model=exp_name, param=param, reference=ref_name)
            summaries.append(s)
            print(f"  test {model.name} (param={param}): ndcg@10={s['ndcg@10']:.4f} recall@10={s['recall@10']:.4f}")
            for metric in ("ndcg@10", "recall@10", "phr@10", "recall_rep@10", "recall_exp@10"):
                t = paired_test(per_user, ref_scores, metric)
                tests.append({"dataset": ds, "model": model.name, "vs": ref_name, **t})

    update_table(OUT / "summary.csv", summaries)
    update_table(OUT / "significance.csv", tests, keys=("dataset", "model", "vs", "metric"))
    update_table(OUT / "val_alpha_curve.csv", curves, keys=("dataset", "balance", "param"))
    sig = pd.DataFrame(tests)
    with pd.option_context("display.width", 200, "display.precision", 4):
        print("\n", sig[["dataset", "model", "vs", "metric", "mean_a", "mean_b", "diff", "t_pvalue",
                         "wilcoxon_pvalue"]].to_string(index=False))
    print(f"\nSaved results to {OUT}")


if __name__ == "__main__":
    main()
