
"""Run the complete Online Shoppers Purchasing Intention project."""

from pathlib import Path
import os
import subprocess
import sys
import time

import pandas as pd

from src.preprocessing import prepare_data, export_split_indices
from src.adaboost_evaluation import run as run_adaboost
from src.advanced_experiments import run_experiments


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "online_shoppers_intention.csv"


def run_step(name, function):
    print(f"\n{'=' * 65}", flush=True)
    print(f"STARTING: {name}", flush=True)
    print(f"{'=' * 65}", flush=True)

    start = time.perf_counter()
    function()
    elapsed = time.perf_counter() - start

    print(f"\nCOMPLETED: {name} ({elapsed:.1f}s)", flush=True)


def main():
    os.chdir(ROOT)
    total_start = time.perf_counter()

    print("ONLINE SHOPPERS PURCHASING INTENTION PROJECT")
    print(f"Project directory: {ROOT}")

    # 1. Download dataset if it is not already available.
    if not DATA_PATH.exists():
        run_step(
            "Dataset download",
            lambda: subprocess.run(
                [sys.executable, "src/download_data.py"],
                cwd=ROOT,
                check=True,
            ),
        )
    else:
        print("\nDataset already exists. Skipping download.")

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset was not created: {DATA_PATH}")

    # 2. Exploratory data analysis.
    run_step(
        "Exploratory data analysis",
        lambda: subprocess.run(
            [sys.executable, "src/eda.py"],
            cwd=ROOT,
            check=True,
        ),
    )

    # 3. Shared preprocessing and split export.
    prepared_data = {}

    def preprocess():
        frame = pd.read_csv(DATA_PATH)
        prepared = prepare_data(frame)
        export_split_indices(prepared)

        prepared_data["prepared"] = prepared

        print(f"Original rows: {prepared.original_rows}")
        print(f"Cleaned rows: {prepared.cleaned_rows}")
        print(f"Duplicates removed: {prepared.duplicates_removed}")
        print(f"Training set: {prepared.X_train.shape}")
        print(f"Test set: {prepared.X_test.shape}")
        print("Split indices exported to outputs/splits.")

    run_step("Shared preprocessing", preprocess)

    prepared = prepared_data["prepared"]

    # 4. Required AdaBoost model and held-out evaluation.
    run_step(
        "AdaBoost evaluation",
        lambda: run_adaboost(data_path=DATA_PATH),
    )

    # 5. Advanced experiments using the shared prepared data.
    run_step(
        "Advanced experiments",
        lambda: run_experiments(prepared),
    )

    total_elapsed = time.perf_counter() - total_start

    print(f"\n{'=' * 65}")
    print("PROJECT PIPELINE COMPLETED SUCCESSFULLY")
    print(f"{'=' * 65}")
    print(f"Total execution time: {total_elapsed:.1f}s")
    print("\nGenerated results:")
    print("  outputs/eda/")
    print("  outputs/splits/")
    print("  outputs/adaboost/")
    print("  outputs/advanced_experiments/")


if __name__ == "__main__":
    main()
