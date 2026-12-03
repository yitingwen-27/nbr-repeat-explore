"""Name -> model constructor, so scripts can build any model from a string."""
from __future__ import annotations

from .. import config
from .assoc_rules import AssociationRules
from .item_sim import ItemSimilarity
from .markov import MarkovChain
from .popularity import GlobalPopularity, PersonalTopFrequency
from .svd import SVDRecommender

MODELS = {
    "global_pop": lambda **p: GlobalPopularity(),
    "personal_freq": lambda **p: PersonalTopFrequency(**p),
    "assoc_rules": lambda **p: AssociationRules(**p),
    "item_jaccard": lambda **p: ItemSimilarity(**p),
    "item_cosine": lambda **p: ItemSimilarity(**p),
    "svd": lambda **p: SVDRecommender(**p),
    "markov": lambda **p: MarkovChain(**p),
}
ALL_MODELS = list(MODELS)


def build(model: str, dataset: str, **overrides):
    """Model with the dataset's default (or tuned) parameters, plus overrides."""
    params = config.model_params(dataset, model)
    params.update(overrides)
    return MODELS[model](**params)
