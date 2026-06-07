"""Download the Amazon ESCI Shopping Queries Dataset parquet files.

The canonical source is the amazon-science/esci-data GitHub repo (Apache-2.0).
The files are stored with Git LFS, so we fetch them from the GitHub media URL.

If the direct download fails (corporate proxy, LFS quota, etc.), the most
reliable fallback is to clone with git-lfs:

    git lfs install
    git clone https://github.com/amazon-science/esci-data.git
    cp esci-data/shopping_queries_dataset/*.parquet data/raw/
"""
from __future__ import annotations

import os
import sys
import urllib.request

RAW_DIR = os.path.join("data", "raw")
BASE = (
    "https://github.com/amazon-science/esci-data/raw/main/"
    "shopping_queries_dataset"
)
FILES = [
    "shopping_queries_dataset_examples.parquet",
    "shopping_queries_dataset_products.parquet",
    "shopping_queries_dataset_sources.csv",
]


def _progress(block_num, block_size, total_size):
    if total_size <= 0:
        return
    pct = min(100, block_num * block_size * 100 / total_size)
    sys.stdout.write(f"\r  {pct:5.1f}%")
    sys.stdout.flush()


def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    for fname in FILES:
        dest = os.path.join(RAW_DIR, fname)
        if os.path.exists(dest) and os.path.getsize(dest) > 1024:
            print(f"[skip] {fname} already present")
            continue
        url = f"{BASE}/{fname}"
        print(f"[get ] {fname}")
        try:
            urllib.request.urlretrieve(url, dest, _progress)
            print("  done")
        except Exception as exc:
            print(f"\n[fail] {fname}: {exc}")
            print("       See the git-lfs fallback in this file's docstring.")
            sys.exit(1)
    print("\nAll files downloaded to", RAW_DIR)


if __name__ == "__main__":
    main()
