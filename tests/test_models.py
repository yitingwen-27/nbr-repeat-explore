import numpy as np

from nbr.data.dataset import leave_last_split
from nbr.evaluation import evaluate_model, summarize
from nbr.models.base import basket_matrix, topn_cooccurrence
from nbr.models.registry import ALL_MODELS, build


def test_topn_cooccurrence_matches_dense():
    rng = np.random.default_rng(0)
    baskets = [np.unique(rng.integers(0, 30, 5)) for _ in range(200)]
    B = basket_matrix(baskets, 30)
    full = (B.T @ B).toarray()
    np.fill_diagonal(full, 0)
    top = topn_cooccurrence(B, B, top_n=5, exclude_diagonal=True, block=7).toarray()
    for i in range(30):
        kept = np.sort(top[i][top[i] > 0])[::-1]
        assert np.allclose(kept, np.sort(full[i])[::-1][: len(kept)])
        assert len(kept) <= 5


def test_every_model_runs_on_every_dataset(processed):
    for ds, data in processed.items():
        split = leave_last_split(data, "test")
        for name in ALL_MODELS:
            overrides = {"min_support": 0.01} if name == "assoc_rules" else {}
            if name == "svd":
                overrides["n_components"] = 8
            model = build(name, ds, **overrides).fit(split.histories, split.n_items)
            for u in range(3):
                rec = model.recommend(u, split.histories[u], 20)
                assert len(rec) == 20 and len(set(rec.tolist())) == 20, (ds, name)
            res = summarize(evaluate_model(model, split, verbose=False))
            assert 0 <= res["ndcg@10"] <= 1, (ds, name)


def test_markov_probabilities():
    hist = [[np.array([0]), np.array([1])], [np.array([0]), np.array([1, 2])], [np.array([0]), np.array([2])]]
    model = build("markov", "tafeng").fit(hist, 3)
    p = model.trans.toarray()
    assert np.allclose(p[0], [0, 2 / 3, 2 / 3])   # item 0 is followed by 1 twice and 2 twice in 3 pairs


def test_mask_restricts_to_explore(processed):
    split = leave_last_split(processed["tafeng"], "test")
    model = build("item_cosine", "tafeng").fit(split.histories, split.n_items)
    hist = split.histories[0]
    seen = np.unique(np.concatenate(hist))
    mask = np.ones(split.n_items, bool)
    mask[seen] = False
    rec = model.recommend(0, hist, 10, mask=mask)
    assert not set(rec.tolist()) & set(seen.tolist())
