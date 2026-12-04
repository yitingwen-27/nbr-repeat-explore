# Repeat or Explore? Classic Pattern-Mining Methods for Next-Basket Recommendation

SI 671 course project, Fall 2026. Yiting Wen.

Next-basket recommendation (NBR): given each user's chronologically ordered baskets,
rank items for their next basket. The project compares the classic data-mining
methods from the course across retail domains with very different repeat behavior
(grocery vs. fashion), separately on **repeat** items (bought before) and **explore**
items (new to the user).

| | Question | Script |
|---|---|---|
| RQ1 | How do classic pattern-mining methods compare across domains with different repeat-purchase rates? | `scripts/run_rq1.py` |
| RQ2 | Can separating repeat and explore items (combining methods strong on each) beat any single method? | `scripts/run_rq2.py` |
| RQ3 | Do promotions distort association rules, and does correcting for them improve recommendations? | `scripts/run_rq3.py` |

## Methods

| Name | Method | Course |
|---|---|---|
| `global_pop` | most frequently bought items | baseline |
| `personal_freq` | user's own most frequent items, time-decayed | baseline |
| `assoc_rules` | Apriori itemsets -> rules X -> y, ranked by confidence (ties: lift) | L3 |
| `item_jaccard`, `item_cosine` | item-item co-purchase similarity | L3-L4 |
| `svd` | truncated SVD of the user-item matrix | L4 |
| `markov` | first-order Markov chain between consecutive baskets | L5 |
| `hybrid_global`, `hybrid_user` | repeat list + explore list merged with a global / user-specific balance (RQ2 candidates) | - |
| `pair_rules_lam*` | promotion-adjusted lift (RQ3) | L3 |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                   # optional; scripts also work without it
pytest                             # ~5 s, runs the whole pipeline on synthetic data
```

## Data

Raw data is not in the repository. Download it and place it as described in
[`data/raw/README.md`](data/raw/README.md):

- Dunnhumby *The Complete Journey*: `data/raw/dunnhumby/transaction_data.csv`
- Ta Feng: `data/raw/tafeng/ta_feng_all_months_merged.csv`
- H&M: `data/raw/hm/transactions_train.csv`

## Running the experiments (in this order)

```bash
# 1. raw -> common basket format (data/processed/), then descriptive statistics
python scripts/preprocess.py --dataset all
python scripts/dataset_stats.py

# 2. (recommended) tune hyper-parameters on the validation split
python scripts/tune.py --dataset dunnhumby
python scripts/tune.py --dataset tafeng
python scripts/tune.py --dataset hm --max-users 10000

# 3. research questions
python scripts/run_rq1.py           # needs step 1
python scripts/run_rq2.py           # needs RQ1 results
python scripts/run_rq3.py           # Dunnhumby only
```

Every script accepts `--help`. Results go to `results/` (not committed):

| Output | Content |
|---|---|
| `results/tables/dataset_stats.csv` | users, items, baskets, basket size, repeat ratio, promotion share |
| `results/rq1/summary.csv`, `ranking.csv`, `fig_rq1.png` | all methods x datasets; overall / repeat / explore metrics |
| `results/rq2/summary.csv`, `significance.csv`, `fig_alpha_*.png` | hybrids vs. best single method |
| `results/rq3/rule_comparison.json`, `summary.csv`, `significance.csv`, `fig_lambda.png` | promoted vs. regular rules; adjusted lift |
| `results/*/per_user/` | per-user scores used for the paired significance tests |

## Experimental design

- **Baskets.** Dunnhumby uses its `BASKET_ID`. For Ta Feng and H&M a basket is all
  items one customer bought on one day.
- **Filtering.** Items in fewer than 10 baskets and users with fewer than 3 baskets
  are removed (repeated until stable). H&M: 50,000 customers with at least 3 baskets
  are sampled at random (seed 42) and their full histories are kept.
  All settings live in `src/nbr/config.py`.
- **Split.** Chronological leave-last-out per user: last basket = test,
  second-to-last = validation (used only for tuning), the rest = training history.
- **Metrics.** Recall@K, NDCG@K, PHR@K for K = 10, 20, computed on all items of the
  target basket and separately on its repeat and explore items (Li et al., 2023).
  `rep_share@K` = share of recommended items the user bought before.
- **Fill rule.** If a method has evidence for fewer than K items, its list is filled
  with globally popular items, so every method returns exactly K items.
- **Significance.** Paired t-test and Wilcoxon signed-rank test on per-user scores.
- **Promotions (RQ3).** A line is promoted if `RETAIL_DISC`, `COUPON_DISC` or
  `COUPON_MATCH_DISC` is non-zero. Recommendations are evaluated on the regular-price
  items of the test basket (`--target baskets` for fully regular-price baskets only).

## Repository structure

```
src/nbr/
  config.py               paths, preprocessing settings, model defaults, tuning grids
  data/                   preprocess.py (raw -> common format), dataset.py (loading, split), stats.py
  models/                 base.py (interface, top-k, co-occurrence), popularity.py, assoc_rules.py,
                          item_sim.py, svd.py, markov.py, hybrid.py, registry.py
  evaluation/             metrics.py, evaluate.py (repeat / explore breakdown), significance.py
  promotion.py            RQ3 rule comparison and promotion-adjusted lift
  experiment.py, plots.py helpers for the scripts
scripts/                  preprocess, dataset_stats, tune, run_rq1, run_rq2, run_rq3
tests/                    unit tests + end-to-end tests on synthetic data in the real file formats
```

## References

- Agrawal, R., & Srikant, R. (1994). Fast algorithms for mining association rules. *VLDB*.
- Hu, H., et al. (2020). Modeling personalized item frequency information for next-basket recommendation. *SIGIR*.
- Li, M., et al. (2023). A next basket recommendation reality check. *ACM TOIS*, 41(4).
- Mansouri, Z., et al. (2026). Repeat-explore-aware grocery next-basket recommendation with time-decayed LightGCN. *Future Internet*, 18(7), 348.
- Ren, P., et al. (2019). RepeatNet: A repeat aware neural recommendation machine for session-based recommendation. *AAAI*.
- Rendle, S., Freudenthaler, C., & Schmidt-Thieme, L. (2010). Factorizing personalized Markov chains for next-basket recommendation. *WWW*.

## AI assistance

<!-- Describe AI-tool use here as required by the SI 671 syllabus. -->
