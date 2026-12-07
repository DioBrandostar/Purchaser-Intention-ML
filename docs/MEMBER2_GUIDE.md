# Member 2 — Required AdaBoost and Evaluation

Branch: `feature/adaboost-evaluation`
Code: `src/adaboost_evaluation.py`
Outputs: `outputs/adaboost/`

## Scope

This work covers only the required AdaBoost model and its evaluation (`docs/TEAM_HANDOFF.md`, section 5). It does not change the shared preprocessing, the split, or any other member's files. It contains no resampling, cross-validation, threshold tuning, hyperparameter tuning or permutation importance. Those belong to other members or are outside the agreed specification.

## Run it

From the repository root, with the shared environment installed (`pip install -r requirements.txt`, Python 3.10–3.12):

```powershell
python src/download_data.py          # only if data/online_shoppers_intention.csv is missing
python -m src.adaboost_evaluation
```

Optional arguments (defaults shown):

```powershell
python -m src.adaboost_evaluation --data-path data/online_shoppers_intention.csv --output-dir outputs/adaboost
```

Use `python -m` from the repository root so that `from src.preprocessing import prepare_data` resolves.

## What the script does

1. Reads the CSV and calls the shared `prepare_data(df)` with its default arguments. It does no cleaning, splitting or encoding of its own.
   - Exact duplicate rows are removed (first kept).
   - Stratified 80/20 split, `random_state=42`.
   - The categorical columns are one-hot encoded, with the encoder fitted on training rows only.
2. Builds the agreed model exactly as specified:

   ```python
   AdaBoostClassifier(
       estimator=DecisionTreeClassifier(max_depth=2, random_state=42),
       n_estimators=200,
       learning_rate=1.0,
       algorithm="SAMME.R",
       random_state=42,
   )
   ```

3. Fits it on `X_train`, `y_train` only.
4. Predicts on `X_test` once, using the default decision rule (`model.predict()`, equivalent to a 0.5 probability threshold), and computes all metrics on the original, unbalanced test distribution.
5. Saves the metrics, report, confusion matrix, per-row test predictions, feature importances, figures and a reproducibility record.

**Expected warning:** scikit-learn 1.4 and 1.5 issue a `FutureWarning` that `SAMME.R` is deprecated and will be removed in 1.6. This is expected; `requirements.txt` pins scikit-learn below 1.6 for this reason. The warning is not suppressed: it is printed and stored in `run_metadata.json`. Do not change the algorithm without team agreement.

## Outputs (`outputs/adaboost/`)

| File | Contents |
|---|---|
| `metrics.json` | Test-set metrics (listed below) and the confusion-matrix cells (tn, fp, fn, tp) |
| `classification_report.txt` | Per-class precision, recall, F1 and support; macro and weighted averages |
| `confusion_matrix.csv` | 2×2 counts (rows = actual, columns = predicted) |
| `test_predictions.csv` | One row per test session: original CSV `row_index`, `y_true`, `y_pred`, `purchase_probability` |
| `feature_importance.csv` | Impurity-based importance for every encoded column, ranked, with its original feature |
| `feature_importance_grouped.csv` | Importance summed per original predictor (for example, all `Month_*` columns combined), with the number of encoded columns in each group |
| `run_metadata.json` | Data file SHA-256 and row counts; split settings and class counts; actual encoded feature count and names; all model parameters; warnings; Python and package versions; git commit (if available); timestamp |
| `figures/confusion_matrix.png` | Counts and row-normalised panels |
| `figures/roc_curve.png` | ROC curve with ROC-AUC |
| `figures/pr_curve.png` | Precision–recall curve with average precision and the purchase base rate |
| `figures/feature_importance_top15.png` | Top 15 encoded features |
| `figures/feature_importance_grouped.png` | Top 15 original predictors (grouped) |

The number of encoded features is not assumed. The script records the value returned by the shared preprocessing (`features.n_encoded_features` in `run_metadata.json`).

## Metrics reported

The positive class is `Revenue = 1` (purchase). All metrics are on the held-out test set.

| Key in `metrics.json` | Meaning |
|---|---|
| `accuracy` | Share of all sessions classified correctly. With about 15% purchases, always predicting "no purchase" already scores about 0.85, so read it together with the metrics below |
| `precision_purchase` | Of sessions predicted as purchases, the share that were purchases |
| `recall_purchase` | Of actual purchases, the share the model found |
| `f1_purchase` | Harmonic mean of purchase precision and recall |
| `macro_f1` | Unweighted mean of the F1 of both classes; treats the minority class as equally important |
| `weighted_f1` | F1 of each class weighted by its support; dominated by the majority class |
| `cohen_kappa` | Agreement between predictions and truth beyond what chance would give (0 = chance level, 1 = perfect) |
| `roc_auc` | Threshold-independent ranking quality; 0.5 = random |
| `pr_auc_average_precision` | Area under the precision–recall curve, computed as average precision. Compare it with the purchase base rate (`test_positive_rate`), which is what a random model would score |

## Reading the feature importance

- **Source:** `AdaBoostClassifier.feature_importances_`, the weighted average of each depth-2 tree's impurity-based (Gini) importances. The values sum to 1.
- **Bias:** impurity-based importance is measured on training data and favours continuous features and features with many possible split points. It shows what the model used to split, not what causes a purchase, and it is not an unbiased estimate of predictive value.
- **One-hot features:** a categorical predictor is split into many encoded columns, each of which gets only a small share. The grouped table sums them so you can compare them with numeric predictors. A group's total can also be inflated simply because it has many columns (see `encoded_columns`).
- **Correlated features:** correlated features can share or take importance from each other.
- Permutation importance is Member 3's task and is not calculated here.

## Reproducibility

- **Split:** `prepare_data()` defaults (stratified, `test_size=0.2`, `random_state=42`).
- **Model:** the AdaBoost seed is 42 and the base tree seed is 42.
- **Data file:** its SHA-256 is recorded, so the team can confirm that everyone used the same CSV.
- **Environment:** package versions and the Python version are recorded for every run.

## Status

- **Code:** written and tested only on a synthetic file with the same columns, to check that it runs and that its outputs are internally consistent. **No results from synthetic data are reported anywhere.**
- **Real results:** pending the real dataset. The test environment could not reach the UCI server. Once `data/online_shoppers_intention.csv` exists, run the command above; `docs/MEMBER2_RESULTS.md` will then be written from the generated outputs only.
