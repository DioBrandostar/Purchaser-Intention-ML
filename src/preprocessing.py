"""Shared train/test splitting and preprocessing utilities.

The split is stratified and reproducible. Encoders are fitted on training
features only; the held-out test set is transformed, never used for fitting.
"""

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder


TARGET = "Revenue"
CATEGORICAL_COLUMNS = ["Month", "VisitorType"]
BINARY_COLUMNS = ["Weekend", TARGET]


@dataclass
class PreparedData:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    encoder: OrdinalEncoder


def prepare_data(
    df: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
) -> PreparedData:
    """Validate, split, and encode the dataset without fitting on test data."""
    if TARGET not in df.columns:
        raise ValueError(f"Expected target column '{TARGET}'.")

    if df[TARGET].isna().any():
        raise ValueError("Target contains missing values; investigate before splitting.")

    data = df.copy()

    # Convert boolean-like fields to integer representation when necessary.
    for column in BINARY_COLUMNS:
        if column not in data.columns:
            raise ValueError(f"Expected column '{column}' is missing.")
        if data[column].dtype == bool:
            data[column] = data[column].astype("int8")

    X = data.drop(columns=[TARGET])
    y = data[TARGET].astype("int8")

    missing_categoricals = [
        col for col in CATEGORICAL_COLUMNS if col not in X.columns
    ]
    if missing_categoricals:
        raise ValueError(
            f"Missing categorical columns: {missing_categoricals}"
        )

    # Split first: all learned preprocessing is fitted on X_train only.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1,
    )
    X_train = X_train.copy()
    X_test = X_test.copy()

    X_train[CATEGORICAL_COLUMNS] = encoder.fit_transform(
        X_train[CATEGORICAL_COLUMNS]
    )
    X_test[CATEGORICAL_COLUMNS] = encoder.transform(
        X_test[CATEGORICAL_COLUMNS]
    )

    return PreparedData(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        encoder=encoder,
    )
