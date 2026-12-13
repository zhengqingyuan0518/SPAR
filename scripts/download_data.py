"""Download the BEIR corpora used by the SPAR experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

from beir import util

BEIR_BASE_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "datasets",
        nargs="*",
        choices=("nq", "hotpotqa", "msmarco"),
        default=["nq", "hotpotqa", "msmarco"],
    )
    parser.add_argument("--output-dir", type=Path, default=Path("datasets"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for dataset in args.datasets:
        url = f"{BEIR_BASE_URL}/{dataset}.zip"
        data_path = util.download_and_unzip(url, str(args.output_dir))
        print(f"[Data] {dataset}: {data_path}")


if __name__ == "__main__":
    main()
