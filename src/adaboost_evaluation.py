"""Member 2: required AdaBoost model and evaluation.

Run from the repository root after downloading the dataset:
    python src/download_data.py
    python -m src.adaboost_evaluation

This module creates no split and no preprocessing of its own. It calls the
shared ``prepare_data()`` from ``src/preprocessing.py`` unchanged, trains the
AdaBoost specification from docs/TEAM_HANDOFF.md section 5 on the training
partition only, and evaluates it once on the agreed held-out test set.

No resampling, cross-validation, threshold tuning or hyperparameter tuning is
performed here; those are outside Member 2's scope.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import warnings
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import AdaBoostClassifier  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    average_precision_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

from src.preprocessing import (  # noqa: E402
    CATEGORICAL_COLUMNS,
    RANDOM_STATE as SPLIT_RANDOM_STATE,
    TEST_SIZE,
    prepare_data,
)

DATA_PATH = Path("data/online_shoppers_intention.csv")
OUTPUT_DIR = Path("outputs/adaboost")
CLASS_NAMES = ["No purchase (0)", "Purchase (1)"]
TOP_N = 15

# Exact specification from docs/TEAM_HANDOFF.md, section 5.
MODEL_RANDOM_STATE = 42
BASE_TREE_PARAMS = {"max_depth": 2, "random_state": MODEL_RANDOM_STATE}
ADABOOST_PARAMS = {
    "n_estimators": 200,
    "learning_rate": 1.0,
    "algorithm": "SAMME.R",
    "random_state": MODEL_RANDOM_STATE,
}

PACKAGES = [
    "pandas", "numpy", "scikit-learn", "imbalanced-learn",
    "matplotlib", "seaborn", "ucimlrepo",
]


def build_model() -> AdaBoostClassifier:
    """Return the agreed AdaBoost model (handoff section 5), unfitted."""
    return AdaBoostClassifier(
        estimator=DecisionTreeClassifier(**BASE_TREE_PARAMS),
        **ADABOOST_PARAMS,
    )


def compute_metrics(y_true, y_pred, y_prob) -> dict:
    """All Member 2 test-set metrics. Positive class = 1 (purchase)."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_purchase": precision_score(y_true, y_pred, zero_division=0),
        "recall_purchase": recall_score(y_true, y_pred, zero_division=0),
        "f1_purchase": f1_score(y_true, y_pred, zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "cohen_kappa": cohen_kappa_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc_average_precision": average_precision_score(y_true, y_prob),
        "test_positive_rate": float(np.mean(y_true)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def encoded_to_original(columns, encoder) -> dict:
    """Map each encoded column name to the original dataset column."""
    mapping = {col: col for col in columns}
    names = list(encoder.get_feature_names_out(CATEGORICAL_COLUMNS))
    position = 0
    for source, categories in zip(encoder.feature_names_in_, encoder.categories_):
        for _ in categories:
            mapping[names[position]] = str(source)
            position += 1
    return mapping


def package_versions() -> dict:
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def plot_confusion(cm: np.ndarray, path: Path) -> None:
    normalised = cm / cm.sum(axis=1, keepdims=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    panels = [(cm, "Counts", "{:d}"), (normalised, "Row-normalised (recall per class)", "{:.1%}")]
    for ax, (values, title, fmt) in zip(axes, panels):
        ax.imshow(values, cmap="Blues", vmin=0)
        ax.set_title(title)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_xticks([0, 1], CLASS_NAMES)
        ax.set_yticks([0, 1], CLASS_NAMES)
        threshold = values.max() / 2
        for (i, j), value in np.ndenumerate(values):
            ax.text(j, i, fmt.format(value), ha="center", va="center",
                    color="white" if value > threshold else "black")
    fig.suptitle("AdaBoost — held-out test set confusion matrix")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_roc(y_true, y_prob, auc: float, path: Path) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.plot(fpr, tpr, label=f"AdaBoost (ROC-AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Random classifier")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_title("ROC curve — held-out test set")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_pr(y_true, y_prob, ap: float, path: Path) -> None:
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    base_rate = float(np.mean(y_true))
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.plot(recall, precision, label=f"AdaBoost (average precision = {ap:.4f})")
    ax.axhline(base_rate, linestyle="--", color="grey",
               label=f"Purchase base rate = {base_rate:.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_ylim(0, 1.02)
    ax.set_title("Precision–recall curve — held-out test set")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_importance(table: pd.DataFrame, label_col: str, title: str, path: Path) -> None:
    top = table.head(TOP_N).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(top) + 1.5))
    ax.barh(top[label_col], top["importance"])
    ax.set_xlabel("Impurity-based importance (share of total; sums to 1)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run(data_path: Path = DATA_PATH, output_dir: Path = OUTPUT_DIR) -> dict:
    if not data_path.exists():
        raise FileNotFoundError(
            f"{data_path} not found. Run 'python src/download_data.py' first."
        )
    out = Path(output_dir)
    figures = out / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    frame = pd.read_csv(data_path)
    prepared = prepare_data(frame)  # shared preprocessing, unchanged defaults
    X_train, X_test = prepared.X_train, prepared.X_test
    y_train = prepared.y_train.astype(int)
    y_test = prepared.y_test.astype(int)
    if not X_train.columns.equals(X_test.columns):
        raise ValueError("Train/test feature columns do not match.")

    model = build_model()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X_train, y_train)          # training partition only
        y_pred = model.predict(X_test)       # single held-out evaluation
        y_prob = model.predict_proba(X_test)[:, 1]
    warning_messages = sorted({f"{w.category.__name__}: {w.message}" for w in caught})
    for message in warning_messages:
        print(f"[warning recorded] {message}")

    # Metrics, classification report, confusion matrix.
    results = compute_metrics(y_test, y_pred, y_prob)
    (out / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    report_text = classification_report(
        y_test, y_pred, labels=[0, 1], target_names=CLASS_NAMES,
        digits=4, zero_division=0,
    )
    (out / "classification_report.txt").write_text(report_text, encoding="utf-8")

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    pd.DataFrame(cm, index=["actual_0", "actual_1"],
                 columns=["predicted_0", "predicted_1"]).to_csv(out / "confusion_matrix.csv")

    pd.DataFrame({
        "row_index": prepared.test_indices,
        "y_true": y_test.to_numpy(),
        "y_pred": y_pred,
        "purchase_probability": y_prob,
    }).to_csv(out / "test_predictions.csv", index=False)

    # Impurity-based feature importance (encoded and grouped).
    mapping = encoded_to_original(X_train.columns, prepared.encoder)
    importance = pd.DataFrame({
        "feature": X_train.columns,
        "original_feature": [mapping[c] for c in X_train.columns],
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False, ignore_index=True)
    importance.insert(0, "rank", range(1, len(importance) + 1))
    importance.to_csv(out / "feature_importance.csv", index=False)

    grouped = (
        importance.groupby("original_feature", as_index=False)
        .agg(importance=("importance", "sum"), encoded_columns=("feature", "count"))
        .sort_values("importance", ascending=False, ignore_index=True)
    )
    grouped.insert(0, "rank", range(1, len(grouped) + 1))
    grouped.to_csv(out / "feature_importance_grouped.csv", index=False)

    # Figures.
    plot_confusion(cm, figures / "confusion_matrix.png")
    plot_roc(y_test, y_prob, results["roc_auc"], figures / "roc_curve.png")
    plot_pr(y_test, y_prob, results["pr_auc_average_precision"], figures / "pr_curve.png")
    plot_importance(importance, "feature",
                    f"AdaBoost impurity-based importance — top {TOP_N} encoded features",
                    figures / "feature_importance_top15.png")
    plot_importance(grouped, "original_feature",
                    "AdaBoost impurity-based importance — grouped by original feature",
                    figures / "feature_importance_grouped.png")

    # Reproducibility record.
    run_metadata = {
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "data": {
            "path": str(data_path),
            "sha256": sha256(data_path),
            "original_rows": prepared.original_rows,
            "cleaned_rows": prepared.cleaned_rows,
            "duplicates_removed": prepared.duplicates_removed,
        },
        "split": {
            "source": "src.preprocessing.prepare_data() with default arguments",
            "test_size": TEST_SIZE,
            "random_state": SPLIT_RANDOM_STATE,
            "stratified": True,
            "train_rows": int(len(y_train)),
            "test_rows": int(len(y_test)),
            "train_class_counts": {str(k): int(v) for k, v in y_train.value_counts().sort_index().items()},
            "test_class_counts": {str(k): int(v) for k, v in y_test.value_counts().sort_index().items()},
        },
        "features": {
            "n_encoded_features": int(X_train.shape[1]),
            "n_original_predictors": int(grouped.shape[0]),
            "categorical_columns_one_hot": CATEGORICAL_COLUMNS,
            "feature_names": list(X_train.columns),
        },
        "model": {
            "class": "sklearn.ensemble.AdaBoostClassifier",
            "specification_source": "docs/TEAM_HANDOFF.md section 5",
            "adaboost_params": ADABOOST_PARAMS,
            "base_estimator": "sklearn.tree.DecisionTreeClassifier",
            "base_estimator_params": BASE_TREE_PARAMS,
            "all_params": {k: repr(v) for k, v in model.get_params(deep=True).items()},
            "n_estimators_fitted": int(len(model.estimators_)),
        },
        "evaluation": {
            "decision_rule": "model.predict() (default)",
            "test_set_used": "once, for final evaluation only",
            "resampling": "none",
            "tuning": "none",
            "feature_importance": "AdaBoostClassifier.feature_importances_ (impurity-based)",
        },
        "warnings": warning_messages,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "packages": package_versions(),
        },
    }
    (out / "run_metadata.json").write_text(json.dumps(run_metadata, indent=2), encoding="utf-8")

    # Console summary.
    print(f"\nRows: {prepared.original_rows} original, {prepared.cleaned_rows} after "
          f"removing {prepared.duplicates_removed} duplicates")
    print(f"Train: {X_train.shape}; test: {X_test.shape}; "
          f"encoded features: {X_train.shape[1]}")
    print("\nClassification report (held-out test set):")
    print(report_text)
    print("Metrics:")
    for key, value in results.items():
        if isinstance(value, float):
            print(f"  {key:<26} {value:.4f}")
    print("\nTop grouped features:")
    print(grouped.head(10).to_string(index=False))
    print(f"\nOutputs saved to: {out.resolve()}")
    return {"metrics": results, "importance": importance,
            "grouped_importance": grouped, "metadata": run_metadata}


def main() -> None:
    parser = argparse.ArgumentParser(description="Member 2 AdaBoost evaluation")
    parser.add_argument("--data-path", type=Path, default=DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    run(args.data_path, args.output_dir)


if __name__ == "__main__":
    main()
