import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import synthetic  # noqa: E402
from nbr.data.dataset import from_frame  # noqa: E402
from nbr.data.preprocess import preprocess  # noqa: E402

WRITERS = {"dunnhumby": synthetic.write_dunnhumby, "tafeng": synthetic.write_tafeng, "hm": synthetic.write_hm}


@pytest.fixture(scope="session")
def processed(tmp_path_factory):
    """Run the real preprocessing on synthetic raw files; returns {dataset: BasketData}."""
    root = tmp_path_factory.mktemp("data")
    out = {}
    for name, write in WRITERS.items():
        raw = root / "raw" / name
        write(raw)
        df = preprocess(name, raw_dir=raw, out_dir=root / "processed", sample_users=100)
        out[name] = from_frame(df, name)
    return out
