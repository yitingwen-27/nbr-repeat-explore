import numpy as np

from nbr.data.dataset import history_items, leave_last_split
from nbr.evaluation import evaluate_model, summarize
from nbr.models.assoc_rules import apriori, generate_rules
from nbr.models.hybrid import RepeatExploreHybrid
from nbr.models.registry import build
from nbr.promotion import PromotionAdjustedRules, compare_rule_sets, mine_rules, regular_price_targets, split_by_promo


def _hybrid(split, **kw):
    return RepeatExploreHybrid(build("personal_freq", "tafeng"), build("item_cosine", "tafeng"), **kw) \
        .fit(split.histories, split.n_items)


def test_hybrid_alpha_controls_repeat_share(processed):
    split = leave_last_split(processed["tafeng"], "test")
    for alpha, lo, hi in ((0.0, 0.0, 0.0), (1.0, 0.99, 1.0)):
        h = _hybrid(split, alpha=alpha)
        u = max(range(50), key=lambda i: len(history_items(split.histories[i])))  # user with many past items
        rec = h.recommend(u, split.histories[u], 10)
        share = np.isin(rec, history_items(split.histories[u])).mean()
        if len(history_items(split.histories[u])) >= 10:
            assert lo <= share <= hi
        assert len(rec) == 10 and len(set(rec.tolist())) == 10


def test_hybrid_prefixes_keep_balance(processed):
    split = leave_last_split(processed["tafeng"], "test")
    h = _hybrid(split, alpha=0.5)
    for u in range(20):
        past = history_items(split.histories[u])
        if len(past) < 10:
            continue
        rec = h.recommend(u, split.histories[u], 20)
        assert abs(np.isin(rec[:10], past).sum() - 5) <= 1


def test_user_balance_runs(processed):
    split = leave_last_split(processed["hm"], "test")
    h = _hybrid(split, balance="user", shrinkage=5)
    assert 0 <= h.user_alpha.min() <= h.user_alpha.max() <= 1
    res = summarize(evaluate_model(h, split, verbose=False))
    assert 0 <= res["ndcg@10"] <= 1


def test_lambda_one_equals_ordinary_pair_rules(processed):
    split = leave_last_split(processed["dunnhumby"], "test")
    m = PromotionAdjustedRules(split.history_promo, lam=1.0, min_support=0.01, min_confidence=0.05,
                               top_n=10_000).fit(split.histories, split.n_items)
    baskets = [b for h in split.histories for b in h]
    ref = generate_rules(apriori(baskets, int(np.ceil(0.01 * len(baskets))), 2), len(baskets), 0.05)
    ref = ref[ref.antecedent.map(len) == 1]
    got = {(int(a), int(c)): conf for a, c, conf in m.rules[["antecedent", "consequent", "confidence"]].itertuples(index=False)}
    want = {(a[0], int(c)): conf for a, c, conf in ref[["antecedent", "consequent", "confidence"]].itertuples(index=False)}
    assert got.keys() == want.keys()
    assert all(np.isclose(got[k], want[k]) for k in want)


def test_promotion_pipeline(processed):
    split = leave_last_split(processed["dunnhumby"], "test")
    promo_b, regular_b = split_by_promo(split.histories, split.history_promo)
    assert promo_b and regular_b
    summary, _ = compare_rule_sets(mine_rules(promo_b, 0.02, 0.05), mine_rules(regular_b, 0.02, 0.05))
    assert 0 <= summary["jaccard_overlap"] <= 1
    targets = regular_price_targets(split, "items")
    for lam in (1.0, 0.0):
        m = PromotionAdjustedRules(split.history_promo, lam=lam, min_support=0.01).fit(split.histories, split.n_items)
        res = summarize(evaluate_model(m, split, targets=targets, verbose=False))
        assert 0 <= res["ndcg@10"] <= 1
