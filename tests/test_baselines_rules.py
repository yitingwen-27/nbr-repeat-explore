from itertools import combinations

import numpy as np

from nbr.data.dataset import leave_last_split
from nbr.evaluation import evaluate_model, summarize
from nbr.models.assoc_rules import AssociationRules, apriori, generate_rules
from nbr.models.base import top_k
from nbr.models.popularity import GlobalPopularity, PersonalTopFrequency


def brute_force_support(baskets, min_count, max_len):
    sup = {}
    for b in baskets:
        for k in range(1, max_len + 1):
            for c in combinations(sorted(b.tolist()), k):
                sup[c] = sup.get(c, 0) + 1
    return {k: v for k, v in sup.items() if v >= min_count}


def test_apriori_matches_brute_force(processed):
    baskets = [b for bs in processed["dunnhumby"].baskets for b in bs][:300]
    assert apriori(baskets, 5, 3) == brute_force_support(baskets, 5, 3)


def test_rules_confidence_and_lift():
    baskets = [np.array(b) for b in ([0, 1], [0, 1], [0, 2], [1, 2], [0, 1, 2])]
    rules = generate_rules(apriori(baskets, 2, 2), len(baskets), 0.0)
    r = rules[(rules.antecedent == (0,)) & (rules.consequent == 1)].iloc[0]
    assert np.isclose(r.confidence, 3 / 4)          # {0,1} in 3 of the 4 baskets with 0
    assert np.isclose(r.lift, (3 / 4) / (4 / 5))     # item 1 is in 4 of 5 baskets


def test_top_k_fill_and_mask():
    scores = np.array([0, 3.0, 0, 1.0, 0])
    fill = np.array([4, 2, 0, 1, 3])
    assert top_k(scores, 4, fill).tolist() == [1, 3, 4, 2]
    mask = np.array([True, False, True, True, True])
    assert top_k(scores, 3, fill, mask).tolist() == [3, 4, 2]


def test_models_run(processed):
    split = leave_last_split(processed["tafeng"], "test")
    for model in (GlobalPopularity(), PersonalTopFrequency(0.8),
                  AssociationRules(min_support=0.01, min_confidence=0.05)):
        model.fit(split.histories, split.n_items)
        rec = model.recommend(0, split.histories[0], 10)
        assert len(rec) == 10 and len(set(rec.tolist())) == 10
        res = summarize(evaluate_model(model, split, verbose=False), model=model.name)
        assert 0 <= res["recall@10"] <= 1


def test_personal_freq_beats_popularity_on_repeat_data(processed):
    split = leave_last_split(processed["tafeng"], "test")
    pop = summarize(evaluate_model(GlobalPopularity().fit(split.histories, split.n_items), split, verbose=False))
    pf = summarize(evaluate_model(PersonalTopFrequency().fit(split.histories, split.n_items), split, verbose=False))
    assert pf["recall@10"] > pop["recall@10"]
