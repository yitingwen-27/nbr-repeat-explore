"""RQ3: do promotions distort association rules, and does correcting for them help?
(Dunnhumby only - the only dataset with discount information.)

    python scripts/run_rq3.py
    python scripts/run_rq3.py --target baskets      # strict: only fully regular-price test baskets

Part A  rules mined from baskets with vs without promoted items -> rule_comparison.json,
        shared_rules.csv, top_rules_promo.csv, top_rules_regular.csv
Part B  promotion-adjusted lift: lam chosen on the validation split, evaluated on the
        regular-price part of each test basket -> summary.csv, significance.csv,
        fig_lambda.png
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from nbr import config  # noqa: E402
from nbr.data import leave_last_split, load_processed  # noqa: E402
from nbr.evaluation import evaluate_model, summarize  # noqa: E402
from nbr.evaluation.significance import paired_test  # noqa: E402
from nbr.experiment import save_per_user  # noqa: E402
from nbr.plots import line_plot  # noqa: E402
from nbr.promotion import (PromotionAdjustedRules, compare_rule_sets, mine_rules,  # noqa: E402
                           regular_price_targets, split_by_promo)

OUT = config.RESULTS_DIR / "rq3"
LAMBDAS = [1.0, 0.75, 0.5, 0.25, 0.0]
SELECT = "ndcg@10"


def rules_model(split, lam, args):
    p = config.model_params("dunnhumby", "assoc_rules")
    return PromotionAdjustedRules(split.history_promo, lam=lam, min_support=p["min_support"],
                                  min_confidence=p["min_confidence"], recent_baskets=p["recent_baskets"],
                                  rank_by=p["rank_by"]).fit(split.histories, split.n_items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="items", choices=["items", "baskets"])
    ap.add_argument("--min-support", type=float, default=None, help="Part A; default: assoc_rules setting")
    ap.add_argument("--min-confidence", type=float, default=None)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_processed("dunnhumby")
    p = config.model_params("dunnhumby", "assoc_rules")
    min_sup = args.min_support or p["min_support"]
    min_conf = args.min_confidence or p["min_confidence"]

    # ---------------- Part A: rule-set comparison (training baskets of the test split)
    test = leave_last_split(data, "test")
    promo_b, regular_b = split_by_promo(test.histories, test.history_promo)
    print(f"Baskets with promoted items: {len(promo_b):,}; without: {len(regular_b):,}")
    if min(len(promo_b), len(regular_b)) < 1000:
        print("WARNING: one group is small; rule comparison will be noisy.")
    r_promo = mine_rules(promo_b, min_sup, min_conf)
    r_reg = mine_rules(regular_b, min_sup, min_conf)
    summary_a, shared = compare_rule_sets(r_promo, r_reg)
    summary_a.update(n_baskets_promo=len(promo_b), n_baskets_regular=len(regular_b),
                     min_support=min_sup, min_confidence=min_conf)
    (OUT / "rule_comparison.json").write_text(json.dumps(summary_a, indent=2))
    shared.sort_values("lift_promo", ascending=False).to_csv(OUT / "shared_rules.csv", index=False)
    r_promo.nlargest(200, "lift").to_csv(OUT / "top_rules_promo.csv", index=False)
    r_reg.nlargest(200, "lift").to_csv(OUT / "top_rules_regular.csv", index=False)
    print(json.dumps(summary_a, indent=2))

    # ---------------- Part B: choose lambda on validation
    val = leave_last_split(data, "val")
    val_targets = regular_price_targets(val, args.target)
    val_scores = []
    for lam in LAMBDAS:
        s = summarize(evaluate_model(rules_model(val, lam, args), val, targets=val_targets, verbose=False))
        val_scores.append(s[SELECT])
        print(f"  val lam={lam:.2f}: {SELECT}={s[SELECT]:.4f} ({s['n_users']} users)")
    best_overall = LAMBDAS[int(np.argmax(val_scores))]
    # the adjusted variant to test against standard lift (lam = 1): best lam < 1 on validation
    adj = [i for i, lam in enumerate(LAMBDAS) if lam < 1]
    best_lam = LAMBDAS[max(adj, key=lambda i: val_scores[i])]
    print(f"Best lambda on validation: {best_overall} (best adjusted lambda < 1: {best_lam})")

    # ---------------- Part B: test (all lambdas reported; best_lam chosen on validation)
    test_targets = regular_price_targets(test, args.target)
    per_user, rows = {}, []
    for lam in LAMBDAS:
        model = rules_model(test, lam, args)
        pu = evaluate_model(model, test, targets=test_targets, verbose=False)
        per_user[lam] = pu
        save_per_user(pu, "rq3", "dunnhumby", model.name)
        rows.append(summarize(pu, dataset="dunnhumby", model=model.name, lam=lam, n_rules=model.n_rules,
                              best_on_val=(lam == best_overall), tested_adjusted=(lam == best_lam),
                              target=args.target))
        print(f"  test lam={lam:.2f}: {SELECT}={rows[-1][SELECT]:.4f}  rules={model.n_rules:,}")
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)

    tests = [{"model": f"lam={best_lam}", "vs": "lam=1 (standard lift)",
              **paired_test(per_user[best_lam], per_user[1.0], m)}
             for m in ("ndcg@10", "recall@10", "phr@10", "ndcg@20", "recall@20")]
    pd.DataFrame(tests).to_csv(OUT / "significance.csv", index=False)
    line_plot(LAMBDAS, {"validation": val_scores, "test": [r[SELECT] for r in rows]},
              "lambda (weight of promotion-driven co-occurrences)", "NDCG@10 (regular-price items)",
              "Promotion-adjusted rules", OUT / "fig_lambda.png")
    with pd.option_context("display.width", 200, "display.precision", 4):
        print("\n", pd.DataFrame(tests).to_string(index=False))
    print(f"\nSaved results to {OUT}")


if __name__ == "__main__":
    main()
