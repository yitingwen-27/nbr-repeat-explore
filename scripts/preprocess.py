"""Convert raw datasets into the common basket format.

Examples:
    python scripts/preprocess.py --dataset dunnhumby
    python scripts/preprocess.py --dataset all
    python scripts/preprocess.py --dataset hm --sample-users 20000
    python scripts/preprocess.py --dataset dunnhumby --item-level commodity   # category-level fallback
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nbr import config  # noqa: E402
from nbr.data.preprocess import preprocess  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=[*config.DATASETS, "all"])
    ap.add_argument("--raw-dir", type=Path, default=None, help="default: data/raw/<dataset>")
    ap.add_argument("--out-dir", type=Path, default=None, help="default: data/processed")
    ap.add_argument("--item-level", default="product", choices=["product", "commodity"],
                    help="Dunnhumby only: use product IDs or commodity categories as items")
    ap.add_argument("--sample-users", type=int, default=None, help="H&M only: number of customers to sample")
    args = ap.parse_args()

    names = config.DATASETS if args.dataset == "all" else [args.dataset]
    for name in names:
        raw_dir = args.raw_dir / name if (args.raw_dir and args.dataset == "all") else args.raw_dir
        preprocess(name, raw_dir=raw_dir, out_dir=args.out_dir,
                   item_level=args.item_level, sample_users=args.sample_users)


if __name__ == "__main__":
    main()
