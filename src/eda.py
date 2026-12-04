"""Exploratory data analysis for the Online Shoppers dataset.

Run after downloading the dataset:
    python src/eda.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


DATA_PATH = Path("data/online_shoppers_intention.csv")
OUTPUT_DIR = Path("outputs/eda")
TARGET = "Revenue"


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Run 'python src/download_data.py' first."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)

    print("=== DATASET OVERVIEW ===")
    print(f"Shape: {df.shape}")
    print("\nData types:")
    print(df.dtypes.to_string())
    print("\nDescriptive statistics:")
    print(df.describe(include="all").transpose().to_string())
    print("\nMissing values:")
    print(df.isna().sum().sort_values(ascending=False).to_string())
    print(f"\nExact duplicate rows: {df.duplicated().sum()}")

    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' is missing.")

    print("\nTarget counts:")
    print(df[TARGET].value_counts(dropna=False).to_string())
    print("\nTarget proportions:")
    print(df[TARGET].value_counts(normalize=True, dropna=False).to_string())

    # Save a compact text report for the team.
    with (OUTPUT_DIR / "eda_summary.txt").open("w", encoding="utf-8") as file:
        file.write(f"Shape: {df.shape}\n\n")
        file.write("Data types:\n")
        file.write(df.dtypes.to_string())
        file.write("\n\nMissing values:\n")
        file.write(df.isna().sum().to_string())
        file.write(f"\n\nExact duplicate rows: {df.duplicated().sum()}\n")
        file.write("\nTarget counts:\n")
        file.write(df[TARGET].value_counts(dropna=False).to_string())
        file.write("\n\nTarget proportions:\n")
        file.write(
            df[TARGET].value_counts(normalize=True, dropna=False).to_string()
        )

    sns.set_theme(style="whitegrid")

    # Class distribution
    plt.figure(figsize=(7, 5))
    ax = sns.countplot(data=df, x=TARGET)
    ax.set_title("Revenue Class Distribution")
    ax.set_xlabel("Revenue")
    ax.set_ylabel("Number of Sessions")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "revenue_distribution.png", dpi=300)
    plt.close()

    # Histograms for numeric predictors
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    df[numeric_cols].hist(figsize=(16, 13), bins=30, edgecolor="black")
    plt.suptitle("Distributions of Numeric Features", y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "numeric_distributions.png", dpi=300)
    plt.close()

    # Correlation heatmap (numeric columns only)
    plt.figure(figsize=(14, 10))
    corr = df[numeric_cols].corr()
    sns.heatmap(corr, cmap="coolwarm", center=0, annot=False, square=False)
    plt.title("Correlation Heatmap of Numeric Features")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=300)
    plt.close()

    print(f"\nEDA outputs saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
