"""Shared cleaning, stratified splitting, and categorical encoding.

All members should use this function and the same defaults so their models
share an identical held-out test set. Exact duplicate rows are removed before
splitting; the number removed is reported in PreparedData.
"""

from dataclasses import dataclass
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder


TARGET = "Revenue"
TEST_SIZE = 0.20
RANDOM_STATE = 42

# These columns are identifiers/categories, not quantities with meaningful
# numeric ordering. Weekend is binary and remains a 0/1 feature.
CATEGORICAL_COLUMNS = [
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
]


@dataclass
class PreparedData:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    encoder: OneHotEncoder
    train_indices: pd.Index
    test_indices: pd.Index
    duplicates_removed: int
    original_rows: int
    cleaned_rows: int


def prepare_data(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> PreparedData:
    """Deduplicate, split reproducibly, and one-hot encode categories.

    Duplicate removal happens before splitting to prevent identical records
    from being distributed across train and test. The encoder is fitted only
    on training data. Unknown test categories are safely ignored.
    """
    if TARGET not in df.columns:
        raise ValueError(f"Expected target column '{TARGET}'.")
    if df[TARGET].isna().any():
        raise ValueError("Target contains missing values; investigate before splitting.")

    missing = [col for col in CATEGORICAL_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing categorical columns: {missing}")
    if "Weekend" not in df.columns:
        raise ValueError("Expected column 'Weekend' is missing.")
    if df.isna().any().any():
        raise ValueError("Dataset contains missing values; investigate before splitting.")

    original_rows = len(df)
    data = df.drop_duplicates(keep="first").copy()
    duplicates_removed = original_rows - len(data)

    # Normalize booleans to 0/1 while leaving the source CSV unchanged.
    for column in ["Weekend", TARGET]:
        if pd.api.types.is_bool_dtype(data[column]):
            data[column] = data[column].astype("int8")

    X = data.drop(columns=[TARGET])
    y = data[TARGET].astype("int8")

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False,
        dtype="float64",
    )
    train_encoded = encoder.fit_transform(X_train_raw[CATEGORICAL_COLUMNS])
    test_encoded = encoder.transform(X_test_raw[CATEGORICAL_COLUMNS])
    encoded_names = encoder.get_feature_names_out(CATEGORICAL_COLUMNS)

    X_train = X_train_raw.drop(columns=CATEGORICAL_COLUMNS).copy()
    X_test = X_test_raw.drop(columns=CATEGORICAL_COLUMNS).copy()

    X_train_encoded = pd.DataFrame(
        train_encoded, columns=encoded_names, index=X_train_raw.index
    )
    X_test_encoded = pd.DataFrame(
        test_encoded, columns=encoded_names, index=X_test_raw.index
    )

    X_train = pd.concat([X_train, X_train_encoded], axis=1).sort_index(axis=1)
    X_test = pd.concat([X_test, X_test_encoded], axis=1).sort_index(axis=1)

    return PreparedData(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        encoder=encoder,
        train_indices=X_train_raw.index.copy(),
        test_indices=X_test_raw.index.copy(),
        duplicates_removed=duplicates_removed,
        original_rows=original_rows,
        cleaned_rows=len(data),
    )


def export_split_indices(
    prepared: PreparedData,
    output_dir: str | Path = "outputs/splits",
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> None:
    """Save original CSV row indices and split metadata for all team members."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    pd.Series(prepared.train_indices, name="row_index").to_csv(
        output_path / "train_indices.csv", index=False
    )
    pd.Series(prepared.test_indices, name="row_index").to_csv(
        output_path / "test_indices.csv", index=False
    )

    metadata = {
        "test_size": test_size,
        "random_state": random_state,
        "stratified": True,
        "duplicate_policy": "Drop exact duplicate rows before splitting; keep first occurrence.",
        "original_rows": prepared.original_rows,
        "cleaned_rows": prepared.cleaned_rows,
        "duplicates_removed": prepared.duplicates_removed,
        "train_rows": len(prepared.train_indices),
        "test_rows": len(prepared.test_indices),
        "categorical_columns": CATEGORICAL_COLUMNS,
        "encoding": "OneHotEncoder(handle_unknown='ignore'), fitted on training data only",
        "target": TARGET,
    }
    (output_path / "split_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
