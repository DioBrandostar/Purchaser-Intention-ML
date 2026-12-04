"""Shared cleaning, stratified splitting, and categorical encoding.

All members should use this function and the same defaults so their models
share an identical held-out test set. Exact duplicate rows are removed before
splitting; the number removed is reported in PreparedData.
"""

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder


TARGET = "Revenue"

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
    test_size: float = 0.20,
    random_state: int = 42,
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
    if df.isna().any().any():
        raise ValueError("Dataset contains missing values; investigate before splitting.")

    original_rows = len(df)
    data = df.drop_duplicates(keep="first").copy()
    duplicates_removed = original_rows - len(data)

    # Normalize booleans to 0/1 while leaving the source CSV unchanged.
    for column in ["Weekend", TARGET]:
        if column not in data.columns:
            raise ValueError(f"Expected column '{column}' is missing.")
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
