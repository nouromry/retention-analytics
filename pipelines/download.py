"""Download the Olist dataset from Kaggle into data/raw_csv/.

    python -m pipelines.download

Uses kagglehub. If Kaggle asks for credentials, create an API token at
kaggle.com -> Settings -> API -> "Create New Token" and put kaggle.json in
~/.kaggle/ (Windows: C:\\Users\\<you>\\.kaggle\\). Or download the zip by hand from
https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce and unzip the CSVs into
data/raw_csv/.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

from pipelines.config import CSV_DIR, KAGGLE_DATASET, RAW_TABLES


def missing_files(csv_dir: Path = CSV_DIR) -> list[str]:
    return [t.file for t in RAW_TABLES if not (csv_dir / t.file).exists()]


def download(csv_dir: Path = CSV_DIR, force: bool = False) -> Path:
    csv_dir.mkdir(parents=True, exist_ok=True)
    if not force and not missing_files(csv_dir):
        print(f"All {len(RAW_TABLES)} CSVs already in {csv_dir} - nothing to download.")
        return csv_dir

    import kagglehub  # imported here so tests don't need it

    print(f"Downloading {KAGGLE_DATASET} from Kaggle ...")
    cache_dir = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    for t in RAW_TABLES:
        matches = list(cache_dir.rglob(t.file))
        if not matches:
            raise FileNotFoundError(f"{t.file} not found in the Kaggle download ({cache_dir})")
        shutil.copy2(matches[0], csv_dir / t.file)
        print(f"  copied {t.file}")

    still_missing = missing_files(csv_dir)
    if still_missing:
        raise FileNotFoundError(f"Missing after download: {still_missing}")
    print(f"Done: {len(RAW_TABLES)} files in {csv_dir}")
    return csv_dir


if __name__ == "__main__":
    download(force="--force" in sys.argv)
