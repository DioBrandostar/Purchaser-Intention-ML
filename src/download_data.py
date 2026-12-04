"""Download the UCI Online Shoppers Purchasing Intention dataset.

Run from the repository root:
    python src/download_data.py
"""

from pathlib import Path

import pandas as pd
from ucimlrepo import fetch_ucirepo


DATA_DIR = Path("data")
OUTPUT_PATH = DATA_DIR / "online_shoppers_intention.csv"
UCI_DATASET_ID = 468


def main() -> None:
    """Fetch the dataset, combine predictors and target, and save locally."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Fetching UCI dataset {UCI_DATASET_ID}...")
    dataset = fetch_ucirepo(id=UCI_DATASET_ID)

    features = dataset.data.features
    target = dataset.data.targets

    if features is None or target is None:
        raise RuntimeError("UCI dataset response did not contain features and target.")

    df = pd.concat([features, target], axis=1)

    if "Revenue" not in df.columns:
        raise ValueError(
            "Expected target column 'Revenue' was not found. "
            f"Available columns: {df.columns.tolist()}"
        )

    df.to_csv(OUTPUT_PATH, index=False)

    print("\nDataset downloaded successfully.")
    print(f"Saved to: {OUTPUT_PATH}")
    print(f"Shape: {df.shape}")
    print("\nColumns:")
    print(df.columns.tolist())
    print("\nFirst five rows:")
    print(df.head().to_string(index=False))


if __name__ == "__main__":
    main()
