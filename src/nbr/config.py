"""Project-wide paths and default settings.

All paths are relative to the repository root, so run scripts from the root:
    python scripts/preprocess.py --dataset dunnhumby
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

DATASETS = ("dunnhumby", "tafeng", "hm")
SEED = 42
KS = (10, 20)

# ---------------------------------------------------------------- preprocessing
PREPROCESS = {
    # min_item_baskets: drop items that appear in fewer baskets than this
    # min_user_baskets: drop users with fewer baskets than this (3 = train + val + test)
    "dunnhumby": {"min_item_baskets": 10, "min_user_baskets": 3},
    "tafeng": {"min_item_baskets": 10, "min_user_baskets": 3},
    "hm": {"min_item_baskets": 10, "min_user_baskets": 3, "sample_users": 50_000},
}

# ---------------------------------------------------------------- model defaults
# These are starting points. scripts/tune.py searches around them on the
# validation split and writes results/tuning/<dataset>.json, which overrides them.
MODEL_DEFAULTS = {
    "global_pop": {},
    "personal_freq": {"decay": 0.9},
    "assoc_rules": {"min_support": 0.001, "min_confidence": 0.05, "max_len": 3,
                    "recent_baskets": 3, "rank_by": "confidence"},
    "item_jaccard": {"metric": "jaccard", "top_n": 100, "decay": 0.9},
    "item_cosine": {"metric": "cosine", "top_n": 100, "decay": 0.9},
    "svd": {"n_components": 64, "decay": 0.9},
    "markov": {"top_n": 200},
}

# Sparser datasets need a lower support threshold for Apriori to find any rules.
DATASET_OVERRIDES = {
    "dunnhumby": {},
    "tafeng": {"assoc_rules": {"min_support": 0.0005}},
    "hm": {"assoc_rules": {"min_support": 0.0002, "min_confidence": 0.02}},
}

# Small grids searched by scripts/tune.py (validation split, metric = NDCG@10).
TUNING_GRID = {
    "personal_freq": {"decay": [0.6, 0.8, 0.9, 1.0]},
    "assoc_rules": {"min_confidence": [0.02, 0.05, 0.1], "recent_baskets": [1, 3, 5]},
    "item_jaccard": {"top_n": [50, 100, 200], "decay": [0.8, 0.9, 1.0]},
    "item_cosine": {"top_n": [50, 100, 200], "decay": [0.8, 0.9, 1.0]},
    "svd": {"n_components": [32, 64, 128], "decay": [0.8, 0.9, 1.0]},
    "markov": {"top_n": [100, 200, 500]},
}


def model_params(dataset: str, model: str) -> dict:
    """Default params for `model` on `dataset`, overridden by tuned values if present."""
    params = dict(MODEL_DEFAULTS.get(model, {}))
    params.update(DATASET_OVERRIDES.get(dataset, {}).get(model, {}))
    tuned_file = RESULTS_DIR / "tuning" / f"{dataset}.json"
    if tuned_file.exists():
        tuned = json.loads(tuned_file.read_text())
        params.update(tuned.get(model, {}))
    return params


def processed_path(dataset: str) -> Path:
    return PROCESSED_DIR / f"{dataset}.csv.gz"
