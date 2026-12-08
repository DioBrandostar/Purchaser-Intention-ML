"""Member 3 advanced experiments for Online Shoppers Purchasing Intention.

Run from the repository root after Member 1's shared preprocessing:
    python -m src.advanced_experiments

The module downloads no data and creates no independent train/test split.
It uses prepare_data() so all members share the agreed stratified split.
"""
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, classification_report,
    confusion_matrix, f1_score, matthews_corrcoef, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.base import clone

RANDOM_STATE = 42
OUTPUT_DIR = Path("outputs/advanced_experiments")


def make_models():
    """Return the three Member 3 models and the agreed AdaBoost baseline."""
    ada = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=2, random_state=RANDOM_STATE),
        n_estimators=200,
        learning_rate=1.0,
        algorithm="SAMME.R",
        random_state=RANDOM_STATE,
    )
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2,
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
        "AdaBoost (baseline)": ada,
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=2,
            random_state=RANDOM_STATE,
        ),
    }


def metrics(y_true, y_pred, y_prob):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
        "mcc": matthews_corrcoef(y_true, y_pred),
    }


def evaluate_models(models, X_train, X_test, y_train, y_test, experiment):
    rows, fitted = [], {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        prediction = model.predict(X_test)
        probability = model.predict_proba(X_test)[:, 1]
        rows.append({"experiment": experiment, "model": name,
                     **metrics(y_test, prediction, probability)})
        fitted[name] = model
    return pd.DataFrame(rows), fitted


def run_experiments(prepared, output_dir=OUTPUT_DIR):
    """Run Member 3 comparisons using Member 1's PreparedData object."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    X_train, X_test = prepared.X_train, prepared.X_test
    y_train, y_test = prepared.y_train.astype(int), prepared.y_test.astype(int)

    if "PageValues" not in X_train.columns:
        raise ValueError("PageValues is required for the ablation experiment.")
    if not X_train.columns.equals(X_test.columns):
        raise ValueError("Train/test feature columns do not match.")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models = make_models()

    # 1. Compare the three additional models against the required AdaBoost baseline.
    base_table, fitted = evaluate_models(
        models, X_train, X_test, y_train, y_test, "Original training data"
    )
    base_table.to_csv(out / "model_comparison.csv", index=False)

    # Confusion matrices and classification reports for each comparison model.
    report_parts = []
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, (name, model) in zip(axes.flat, fitted.items()):
        pred = model.predict(X_test)
        cm = confusion_matrix(y_test, pred)
        ax.imshow(cm, cmap="Blues")
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_xticks([0, 1], ["No purchase", "Purchase"])
        ax.set_yticks([0, 1], ["No purchase", "Purchase"])
        for (i, j), value in np.ndenumerate(cm):
            ax.text(j, i, str(value), ha="center", va="center")
        report_parts.append(f"## {name}\n{classification_report(y_test, pred, zero_division=0)}")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrices.png", dpi=160)
    plt.close(fig)
    (out / "classification_reports.txt").write_text(
        "\n\n".join(report_parts), encoding="utf-8"
    )

    # 2. SMOTE: it is fitted only within the training side of each pipeline.
    # The data is one-hot encoded by Member 1; SMOTE can create fractional
    # dummy-feature values, so interpret this as an experimental comparison.
    smote_rows = []
    for name, model in models.items():
        smote_model = ImbPipeline([
            ("smote", SMOTE(random_state=RANDOM_STATE, k_neighbors=5)),
            ("model", clone(model)),
        ])
        smote_model.fit(X_train, y_train)
        pred = smote_model.predict(X_test)
        prob = smote_model.predict_proba(X_test)[:, 1]
        smote_rows.append({"experiment": "SMOTE on training data only",
                           "model": name, **metrics(y_test, pred, prob)})
    pd.DataFrame(smote_rows).to_csv(out / "smote_comparison.csv", index=False)

    # 3. PageValues ablation: same split and models, one feature removed.
    X_train_no_page = X_train.drop(columns=["PageValues"])
    X_test_no_page = X_test.drop(columns=["PageValues"])
    ablation_table, _ = evaluate_models(
        make_models(), X_train_no_page, X_test_no_page,
        y_train, y_test, "Without PageValues",
    )
    ablation_table.to_csv(out / "pagevalues_ablation.csv", index=False)

    # 4. Stratified 5-fold CV on training partition only (test set excluded).
    scoring = {
        "accuracy": "accuracy", "precision": "precision", "recall": "recall",
        "f1": "f1", "roc_auc": "roc_auc", "pr_auc": "average_precision",
    }
    cv_rows = []
    for name, model in models.items():
        result = cross_validate(
            model, X_train, y_train, cv=cv, scoring=scoring,
            n_jobs=-1, return_train_score=False,
        )
        row = {"model": name}
        for metric in scoring:
            values = result[f"test_{metric}"]
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_std"] = float(np.std(values, ddof=1))
        cv_rows.append(row)
    pd.DataFrame(cv_rows).to_csv(out / "stratified_5fold_cv.csv", index=False)

    # 5. Threshold search: use out-of-fold TRAIN probabilities, never y_test.
    ada_oof = cross_val_predict(
        make_models()["AdaBoost (baseline)"], X_train, y_train,
        cv=cv, method="predict_proba", n_jobs=-1,
    )[:, 1]
    threshold_rows = []
    for threshold in np.arange(0.10, 0.91, 0.01):
        pred = (ada_oof >= threshold).astype(int)
        threshold_rows.append({
            "threshold": round(float(threshold), 2),
            "precision": precision_score(y_train, pred, zero_division=0),
            "recall": recall_score(y_train, pred, zero_division=0),
            "f1": f1_score(y_train, pred, zero_division=0),
        })
    threshold_df = pd.DataFrame(threshold_rows)
    threshold_df.to_csv(out / "threshold_search.csv", index=False)
    best = threshold_df.loc[threshold_df["f1"].idxmax()]
    selected_threshold = float(best["threshold"])

    # Evaluate the selected threshold once on the held-out test set.
    ada_test_prob = fitted["AdaBoost (baseline)"].predict_proba(X_test)[:, 1]
    tuned_pred = (ada_test_prob >= selected_threshold).astype(int)
    threshold_summary = {
        "selection": "Highest F1 on 5-fold out-of-fold training predictions",
        "threshold": selected_threshold,
        "training_oof_precision": float(best["precision"]),
        "training_oof_recall": float(best["recall"]),
        "training_oof_f1": float(best["f1"]),
        "test_metrics_at_selected_threshold": metrics(y_test, tuned_pred, ada_test_prob),
    }
    (out / "threshold_summary.json").write_text(
        json.dumps(threshold_summary, indent=2), encoding="utf-8"
    )

    # 6. Permutation importance for AdaBoost; run as a final held-out diagnostic.
    # Do not use these test-set importances to repeatedly tune the model.
    perm = permutation_importance(
        fitted["AdaBoost (baseline)"], X_test, y_test,
        scoring="f1", n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1,
    )
    importance = pd.DataFrame({
        "feature": X_train.columns,
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std,
    }).sort_values("importance_mean", ascending=False)
    importance.to_csv(out / "permutation_importance.csv", index=False)
    top = importance.head(15).sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"])
    ax.set_xlabel("Decrease in F1 after shuffling")
    ax.set_title("AdaBoost permutation importance — top 15 features")
    fig.tight_layout()
    fig.savefig(out / "permutation_importance.png", dpi=160)
    plt.close(fig)

    combined = pd.concat([base_table, ablation_table], ignore_index=True)
    combined.to_csv(out / "all_experiment_results.csv", index=False)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(base_table["model"], base_table["f1"])
    ax.set_ylabel("Test F1-score")
    ax.set_title("Baseline model comparison")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(out / "model_comparison_f1.png", dpi=160)
    plt.close(fig)

    print("\nMember 3 baseline comparison:")
    print(base_table.round(4).to_string(index=False))
    print(f"Selected AdaBoost threshold (training OOF F1): {selected_threshold:.2f}")
    print(f"Results saved to: {out.resolve()}")
    return {"baseline": base_table, "ablation": ablation_table,
            "threshold": threshold_summary, "importance": importance}


def main():
    from src.preprocessing import prepare_data
    data_path = Path("data/online_shoppers_intention.csv")
    if not data_path.exists():
        raise FileNotFoundError(
            "Dataset not found. Run: python src/download_data.py"
        )
    frame = pd.read_csv(data_path)
    prepared = prepare_data(frame)
    print(
        f"Rows: {prepared.cleaned_rows}; duplicates removed: "
        f"{prepared.duplicates_removed}; train: {prepared.X_train.shape}; "
        f"test: {prepared.X_test.shape}"
    )
    run_experiments(prepared)


if __name__ == "__main__":
    main()
